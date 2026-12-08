"""
RL sim client for BEHAVIOR: runs one OmniGibson env and talks to the RL policy server
(serve_policy --rl pld_train). Per step it sends the obs and the outcome of the last action
(success, terminated, truncated) and applies the action in the reply; a None reply means
the episode is over. Runs in BEHAVIOR's environment, not ours (it imports OmniGibson).
tyro comes with BEHAVIOR's eval install (through JoyLo).

Usage (start the server first; envs wait for it):
    # our env: RL policy server on GPU 0
    uv run python -m pi05.serving.serve_policy --checkpoint-dir <base_ckpt> \
        --task-name radio --rl pld_train --device cuda:0 --port 8000

    # BEHAVIOR's env: one env on GPU 1 (short test: 2 instances, 2 episodes, 200 steps)
    OMNIGIBSON_GPU_ID=1 python b1k_env/rollout.py --task-name radio --num-instances 2 \
        --num-episodes 2 --max-steps 200

    # Many envs: use b1k_env/launch.py, which sets --env-index and --num-envs per env.

    
Probe stage (collecting data to distill pi0.5): server with --rl pld_probe, envs with
--record-dir; see pi05/data_pipeline/dataset_writer.py.
"""

import json
import logging
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import omnigibson as og
import torch
import tyro
from gello.robots.sim_robot.og_teleop_cfg import DISABLED_TRANSITION_RULES
from gello.robots.sim_robot.og_teleop_utils import generate_robot_config, load_available_tasks
from omnigibson.learning.utils.eval_utils import (
    PROPRIOCEPTION_INDICES,
    ROBOT_CAMERA_NAMES,
    TASK_NAMES_TO_INDICES,
    flatten_obs_dict,
    generate_basic_environment_config,
)
from omnigibson.macros import gm
from omnigibson.utils.asset_utils import get_task_instance_path
from omnigibson.utils.python_utils import recursively_convert_to_torch
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect

from msgpack_numpy import packb, unpackb

# Same simulator settings as BEHAVIOR's eval (eval.py sets these before the app launches).
gm.HEADLESS = True
gm.ENABLE_FLATCACHE = True
gm.USE_GPU_DYNAMICS = False
gm.ENABLE_TRANSITION_RULES = True


@dataclass
class RolloutConfig:
    task_name: str  # BEHAVIOR task, e.g. radio
    host: str = "localhost"  # RL policy server
    port: int = 8000

    # Instances this env runs: episode e uses instance number (env_index + e * num_envs)
    # of the selected instances (instance_ids, or the first num_instances, or all), cycling.
    env_index: int = 0  # 0 .. num_envs - 1, set by the launcher
    num_envs: int = 1

    # Training instances to use: an explicit list, or the first K; neither = all.
    instance_ids: list[str] | None = None
    num_instances: int | None = None

    # Episodes to run before exiting; None = until the server closes (training finished).
    num_episodes: int | None = None
    seed: int = 0  # shuffles the instance order

    # Episode time limit in env steps; None = 2x the mean human demo length (as in eval).
    max_steps: int | None = None

    # Probe stage: save each successful episode as one .npz here (see dataset_writer.py).
    record_dir: Path | None = None


def to_numpy(value):
    """
    Env obs values are torch tensors; msgpack needs numpy.
    """
    return value.cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


class PolicyClient:
    """
    Websocket client for the RL policy server (same msgpack format as BEHAVIOR's eval).
    """

    def __init__(self, host: str, port: int, retry_seconds: float = 5.0):
        # The server may still be loading pi0.5: retry until it accepts the connection.
        url = f"ws://{host}:{port}"
        while True:
            try:
                self.connection = connect(url, compression=None, max_size=None)
                break
            except OSError:
                print(f"waiting for policy server at {url} ...")
                time.sleep(retry_seconds)
        self.metadata = unpackb(self.connection.recv())  # sent once on connect

    def send(self, obs: dict, success=False, terminated=False, truncated=False):
        """
        Send obs + outcome of the last action. Returns action (1, 23), or None = episode over.
        """
        message = {key: to_numpy(value) for key, value in obs.items()}
        message.update(
            success=bool(success), terminated=bool(terminated), truncated=bool(truncated)
        )
        self.connection.send(packb(message))
        reply = self.connection.recv()
        if isinstance(reply, str):  # the server sends its traceback as text on errors
            raise RuntimeError(f"policy server error:\n{reply}")
        return unpackb(reply)["action"]


# Dataset camera names (training order) -> BEHAVIOR camera; the obs key adds "::rgb".
CAMERAS = ("head", "left_wrist", "right_wrist")
PROPRIO_KEY = "robot_r1::proprio"


class EpisodeRecorder:
    """
    Keeps one episode's steps in RAM (~450 KB per step: 3 images + proprio + action) and
    saves it as one .npz if it succeeded; failed episodes are dropped. Each step pairs the
    obs with the action then applied, as in the demos. dataset_writer.py converts the files.
    """

    def __init__(self, record_dir: Path, task_name: str, env_index: int):
        self.record_dir = record_dir
        self.task_name = task_name
        self.env_index = env_index
        record_dir.mkdir(parents=True, exist_ok=True)

    def start(self, instance_id: str) -> None:
        self.instance_id = instance_id
        self.images = {camera: [] for camera in CAMERAS}
        self.proprio, self.actions = [], []

    def add(self, obs: dict, action) -> None:
        for camera in CAMERAS:
            key = f"{ROBOT_CAMERA_NAMES['R1Pro'][camera]}::rgb"
            self.images[camera].append(to_numpy(obs[key])[..., :3])  # drop alpha
        self.proprio.append(to_numpy(obs[PROPRIO_KEY]).astype(np.float32))
        self.actions.append(np.asarray(action, dtype=np.float32).reshape(-1))

    def save(self, episode: int) -> Path:
        """
        Write atomically: to .partial, then rename, so the writer never sees half a file.
        """
        stamp = time.strftime("%Y%m%d-%H%M%S")
        path = self.record_dir / f"{self.task_name}_env{self.env_index}_ep{episode}_{stamp}.npz"
        partial = path.with_suffix(".partial")
        with open(partial, "wb") as f:  # a file handle: savez would otherwise append .npz
            np.savez_compressed(
                f,
                **{camera: np.stack(frames) for camera, frames in self.images.items()},
                proprio=np.stack(self.proprio),  # (T, 256) raw, as in the demos
                action=np.stack(self.actions),  # (T, 23) robot units, as executed
                task_name=self.task_name,
                instance_id=self.instance_id,
            )
        os.replace(partial, path)
        return path


def load_task_episodes(task_name: str) -> list[dict]:
    """
    The task's human demo episodes, from BEHAVIOR's metadata (episodes.jsonl).
    """
    path = os.path.join(
        gm.DATA_PATH, "2025-challenge-task-instances", "metadata", "episodes.jsonl"
    )
    task_index = TASK_NAMES_TO_INDICES[task_name]
    with open(path) as f:
        episodes = [json.loads(line) for line in f]
    return [e for e in episodes if e["episode_index"] // 10_000 == task_index]


def default_max_steps(task_name: str) -> int:
    """
    BEHAVIOR eval's default time limit: 2x the mean human demo length.
    """
    lengths = [episode["length"] for episode in load_task_episodes(task_name)]
    return int(2 * sum(lengths) / len(lengths))


def make_env(task_name: str, max_steps: int):
    """
    BEHAVIOR env set up as in BEHAVIOR's eval: R1Pro, proprio + RGB, three 224x224 cameras,
    the task's seed instance loaded.

    max_steps: time limit (the env returns truncated).
    """
    for rule in DISABLED_TRANSITION_RULES:
        rule.ENABLED = False

    available_tasks = load_available_tasks()
    assert task_name in available_tasks, f"unknown task: {task_name}"
    task_cfg = available_tasks[task_name][0]  # seed instance; others are swapped in later

    cfg = generate_basic_environment_config(task_name=task_name, task_cfg=task_cfg)
    robot = generate_robot_config(task_name=task_name, task_cfg=task_cfg)
    robot["obs_modalities"] = ["proprio", "rgb"]
    robot["proprio_obs"] = list(PROPRIOCEPTION_INDICES["R1Pro"].keys())
    cfg["robots"] = [robot]
    cfg["task"]["termination_config"]["max_steps"] = max_steps
    cfg["task"]["include_obs"] = False
    env = og.Environment(configs=cfg)

    # Cameras as in BEHAVIOR's data and eval: 224 x 224, head camera aperture 40.
    sensors = env.robots[0].sensors
    for camera_id, camera_name in ROBOT_CAMERA_NAMES["R1Pro"].items():
        sensor = sensors[camera_name.split("::")[1]]
        if camera_id == "head":
            sensor.horizontal_aperture = 40.0
        sensor.image_height = 224
        sensor.image_width = 224
    env.load_observation_space()
    return env


def training_instance_ids(task_name: str) -> list[str]:
    """
    The task's training instances (behind its human demos), each once, in file order.
    """
    ids = [str((e["episode_index"] // 10) % 1000) for e in load_task_episodes(task_name)]
    return list(dict.fromkeys(ids))  # drop repeats, keep order


def select_instances(config: RolloutConfig) -> list[str]:
    """
    Instances to train on: instance_ids, or the first num_instances, or all.
    """
    all_ids = training_instance_ids(config.task_name)
    if config.instance_ids:
        unknown = [i for i in config.instance_ids if i not in all_ids]
        if unknown:
            raise ValueError(f"not training instances of {config.task_name}: {unknown}")
        return list(config.instance_ids)
    if config.num_instances:
        return all_ids[: config.num_instances]
    return all_ids


def instance_for_episode(pool: list[str], config: RolloutConfig, episode: int) -> str:
    """
    Global round-robin: episode e of this env takes position env_index + e * num_envs.
    The pool is reshuffled each pass, with the same seed in every env, so envs agree on
    the order and do not run the same instance at once (when pool >= num_envs).
    """
    position = config.env_index + episode * config.num_envs
    order = list(pool)
    random.Random(config.seed + position // len(pool)).shuffle(order)  # one order per pass
    return order[position % len(pool)]


def tro_state_path(env, instance_id: str) -> str:
    """
    File holding an instance's saved object states and robot pose.
    """
    task = env.task
    filename = task.get_cached_activity_scene_filename(
        scene_model=task.scene_name,
        activity_name=task.activity_name,
        activity_definition_id=task.activity_definition_id,
        activity_instance_id=instance_id,
    )
    return os.path.join(
        get_task_instance_path(task.scene_name),
        f"json/{task.scene_name}_task_{task.activity_name}_instances/{filename}-tro_state.json",
    )


def load_task_instance(env, instance_id: str) -> None:
    """
    Swap an instance into the loaded scene (no rebuild): restore the robot pose and object
    states, let objects settle, and make it the state that env.reset() returns to.
    """
    with open(tro_state_path(env, instance_id)) as f:
        tro_state = recursively_convert_to_torch(json.load(f))
    robot = env.robots[0]
    for key, state in tro_state.items():
        if key == "robot_poses":
            pose = state[robot.model_name][0]
            robot.set_position_orientation(pose["position"], pose["orientation"])
            env.scene.write_task_metadata(key=key, data=state)
        else:
            env.task.object_scope[key].load_state(state, serialized=False)

    # Loading states can make small objects jitter; hold them still for a few physics steps.
    for _ in range(25):
        og.sim.step_physics()
        for entity in env.task.object_scope.values():
            if not entity.is_system and entity.exists:
                entity.keep_still()

    env.scene.update_initial_file()
    env.scene.reset()


def main(config: RolloutConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    log = logging.getLogger(f"rollout.env{config.env_index}")

    # Instances: chosen and checked before the slow parts, so a bad ID fails in seconds.
    pool = select_instances(config)
    if not pool:
        raise ValueError(f"no training instances selected for {config.task_name}")

    max_steps = config.max_steps or default_max_steps(config.task_name)
    env = make_env(config.task_name, max_steps)
    missing = [i for i in pool if not os.path.exists(tro_state_path(env, i))]
    if missing:
        raise FileNotFoundError(f"instance files missing for: {missing}")
    log.info("%d instances, max_steps %d", len(pool), max_steps)

    recorder = None
    if config.record_dir is not None:
        recorder = EpisodeRecorder(config.record_dir, config.task_name, config.env_index)

    client = PolicyClient(config.host, config.port)
    episode = 0
    try:
        while config.num_episodes is None or episode < config.num_episodes:
            instance_id = instance_for_episode(pool, config, episode)
            load_task_instance(env, instance_id)
            obs = flatten_obs_dict(env.reset()[0])
            action = client.send(obs)

            if recorder:
                recorder.start(instance_id)

            # Step until the server replies None (it saw terminated or truncated).
            steps, success = 0, False
            while action is not None:
                if recorder:
                    recorder.add(obs, action)  # obs_t with the action applied to it, as in demos
                raw_obs, _, terminated, truncated, info = env.step(action, n_render_iterations=1)
                obs = flatten_obs_dict(raw_obs)
                steps += 1
                success = bool(info["done"]["success"])
                action = client.send(
                    obs, success=success, terminated=terminated, truncated=truncated
                )
            log.info(
                "episode %d  instance %s  steps %d  success %s",
                episode, instance_id, steps, success,
            )
            if recorder and success:
                log.info("saved %s", recorder.save(episode))
            episode += 1
    except ConnectionClosed:
        log.info("policy server closed the connection (training finished or server stopped)")
    finally:
        og.shutdown()


if __name__ == "__main__":
    main(tyro.cli(RolloutConfig))