"""
Starts N RL envs (b1k_env/rollout.py), one per GPU, against one RL policy server.
Envs start a little apart (simulator startup is heavy) and an env that exits is restarted
while the server is still up. Runs in BEHAVIOR's environment.

Usage (start the server first):
    python b1k_env/launch.py --task-name radio --gpus 1 2 3 4 5 6 7 --num-instances 20
"""

import os
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import tyro

ROLLOUT = Path(__file__).with_name("rollout.py")


@dataclass
class LaunchConfig:
    task_name: str  # BEHAVIOR task, e.g. radio
    gpus: list[int]  # one env per GPU; env_index = position in this list
    host: str = "localhost"  # RL policy server
    port: int = 8000
    # Passed on to every env (see rollout.py).
    instance_ids: list[str] | None = None
    num_instances: int | None = None
    max_steps: int | None = None
    seed: int = 0
    stagger_seconds: float = 60.0  # wait between env starts
    max_restarts: int = 5  # per env, while the server is up
    log_dir: Path = Path("rl_env_logs")  # one log file per env
    record_dir: Path | None = None  # probe stage: all envs save successful episodes here


def server_up(host: str, port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/healthz", timeout=5):
            return True
    except OSError:
        return False


def start_env(config: LaunchConfig, env_index: int) -> subprocess.Popen:
    """
    One rollout.py process on its GPU; output goes to log_dir/env<index>.log.
    """
    # fmt: off
    cmd = [
        sys.executable, str(ROLLOUT),
        "--task-name", config.task_name,
        "--host", config.host,
        "--port", str(config.port),
        "--env-index", str(env_index),
        "--num-envs", str(len(config.gpus)),
        "--seed", str(config.seed),
    ]
    # fmt: on
    if config.instance_ids:
        cmd += ["--instance-ids", *config.instance_ids]
    if config.num_instances:
        cmd += ["--num-instances", str(config.num_instances)]
    if config.max_steps:
        cmd += ["--max-steps", str(config.max_steps)]
    if config.record_dir:
        cmd += ["--record-dir", str(config.record_dir)]

    log_file = open(config.log_dir / f"env{env_index}.log", "a")
    gpu_env = {**os.environ, "OMNIGIBSON_GPU_ID": str(config.gpus[env_index])}
    return subprocess.Popen(cmd, env=gpu_env, stdout=log_file, stderr=subprocess.STDOUT)


def main(config: LaunchConfig) -> None:
    config.log_dir.mkdir(parents=True, exist_ok=True)
    envs = {}  # env_index -> running process
    restarts = dict.fromkeys(range(len(config.gpus)), 0)
    try:
        for env_index in range(len(config.gpus)):
            envs[env_index] = start_env(config, env_index)
            print(f"started env {env_index} on GPU {config.gpus[env_index]}")
            if env_index < len(config.gpus) - 1:
                time.sleep(config.stagger_seconds)

        # Watch: an exited env is restarted while the server is up; otherwise it is done.
        while envs:
            time.sleep(10)
            for env_index, process in list(envs.items()):
                if process.poll() is None:  # still running
                    continue
                if not server_up(config.host, config.port):
                    print(f"env {env_index} exited; server is down (training finished?)")
                    del envs[env_index]
                elif restarts[env_index] < config.max_restarts:
                    restarts[env_index] += 1
                    print(f"env {env_index} exited; restart {restarts[env_index]}")
                    envs[env_index] = start_env(config, env_index)
                else:
                    print(f"env {env_index} exited; no restarts left")
                    del envs[env_index]
    except KeyboardInterrupt:  # Ctrl-C: stop all envs
        for process in envs.values():
            process.terminate()


if __name__ == "__main__":
    main(tyro.cli(LaunchConfig))