"""
Probe episodes -> training dataset, to distill RL-fine-tuned behavior into pi0.5
(PLD's Distill stage). Runs in our env, on CPU.

Workflow (after RL training has produced a residual checkpoint):

  1. Probe (GPU box): RL policy server in pld_probe mode, envs recording. Per episode,
     pi0.5 acts alone for a random number of steps, then pi0.5 + residual. Each env keeps
     the running episode in CPU RAM and saves it as one .npz if it succeeded.

         # our env, GPU 0
         uv run python -m pi05.serving.serve_policy \
             --checkpoint-dir <base_ckpt> \
             --rl-checkpoint <rl_ckpt> \
             --rl pld_probe \
             --task-name radio \
             --device cuda:0 \
             --port 8000

         # BEHAVIOR's env, GPUs 1-7
         python b1k_env/launch.py \
             --task-name radio \
             --gpus 1 2 3 4 5 6 7 \
             --record-dir probe_episodes

  2. Convert (CPU, this script): .npz files -> dataset in our training format, the same
     layout as prepare_dataset.py (H.264 video per camera, parquet per episode, meta/,
     norm_stats.json).

         uv run python -m pi05.data_pipeline.distill_dataset_writer \
             --episodes-dir probe_episodes \
             --out-dir prepared_data/probe \
             --reference-dir prepared_data/behavior \
             --checkpoint-dir <base_ckpt>

  3. Distill (GPU): fine-tune pi0.5 on the new dataset, starting from the base weights.
     Use a new --exp-name (a run folder with checkpoints would need --resume). The
     residual is not needed afterwards.

         uv run python -m pi05.train pi05_b1k \
             --dataset-dir prepared_data/probe \
             --pretrained-path <base_ckpt>/model.safetensors \
             --exp-name pi05_b1k_distill

All at once or interleaved: run step 2 once after probing, or repeatedly while probing
runs (e.g. when disk fills up). Each run converts only the .npz files present, appends
them as new episodes, and deletes each .npz once its episode is safely written. Both ways
give the same dataset.

Data notes:
  - norm_stats.json is copied from the base checkpoint, not recomputed: the distilled
    model must keep the normalization it was trained with.
  - meta/info.json (path templates, features) and meta/tasks.jsonl (prompts) come from
    the reference dataset; only its meta/ folder is needed, not the videos.
  - Split: the first val_episodes episodes written are "val", the rest "train", so the
    split never changes when more episodes are appended.
  - Storage is CPU RAM and disk only: ~450 KB per step while an env records, compressed
    .npz files on disk until converted, then small H.264 videos.
"""

import json
import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tyro

from pi05.data_pipeline.norm_stats import NORM_STATS_FILE
from pi05.data_pipeline.prepare_dataset import (
    PrepareConfig,
    check_frame_access,
    episode_paths,
    write_h264,
)

logger = logging.getLogger(__name__)

PREPARE = PrepareConfig()  # same cameras, image size and encoding as the demos


@dataclass
class DistillDatasetConfig:
    episodes_dir: Path  # .npz episodes saved by rollout.py --record-dir
    checkpoint_dir: Path  # base pi0.5 checkpoint: its norm_stats.json is copied
    out_dir: Path = Path("prepared_data/probe")

    # Our prepared BEHAVIOR dataset. Only meta/info.json and meta/tasks.jsonl are read,
    # so on a machine without the videos, copying its meta/ folder is enough.
    reference_dir: Path = Path("prepared_data/behavior")
    val_episodes: int = 5  # per task: the first ones written are "val", the rest "train"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


def write_atomic(path: Path, text: str) -> None:
    """
    Write to .partial, then rename: readers never see half a file.
    """
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text)
    os.replace(partial, path)


def setup_output(config: DistillDatasetConfig) -> tuple[dict, dict]:
    """
    On the first run, create out_dir from the reference and the checkpoint.
    Returns info.json and the reference's task rows by task name.
    """
    reference_meta = config.reference_dir / "meta"
    for name in ("info.json", "tasks.jsonl"):
        if not (reference_meta / name).exists():
            raise FileNotFoundError(f"reference dataset file missing: {reference_meta / name}")

    meta = config.out_dir / "meta"
    if not (meta / "info.json").exists():
        meta.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(reference_meta / "tasks.jsonl", meta / "tasks.jsonl")
        shutil.copyfile(
            config.checkpoint_dir / NORM_STATS_FILE, config.out_dir / NORM_STATS_FILE
        )
        # Copied last: its presence marks the setup as done.
        shutil.copyfile(reference_meta / "info.json", meta / "info.json")

    info = json.loads((meta / "info.json").read_text())
    tasks = {row["task_name"]: row for row in read_jsonl(reference_meta / "tasks.jsonl")}
    return info, tasks


def write_episode(data, episode_index: int, info: dict, out_dir: Path) -> int:
    """
    One recorded episode -> one video per camera + one parquet. Returns its length.
    """
    length = len(data["action"])
    parquet_path, video_paths = episode_paths(out_dir, info, episode_index, PREPARE.cameras)

    for camera, path in video_paths.items():
        frames = data[camera]
        if len(frames) != length:
            raise ValueError(f"{camera}: {len(frames)} frames, {length} actions")
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial.mp4")  # .mp4 last: PyAV picks the format by it
        write_h264(partial, frames, PREPARE.image_size, PREPARE.keyframe_interval, PREPARE.crf)
        check_frame_access(partial, length)  # random access works as training reads it
        os.replace(partial, path)

    # The two columns the dataloader reads, with the demos' types: state float64, action float32.
    table = pa.table({
        "observation.state": pa.array(list(data["proprio"]), type=pa.list_(pa.float64())),
        "action": pa.array(list(data["action"]), type=pa.list_(pa.float32())),
    })
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    partial = parquet_path.with_name(parquet_path.name + ".partial")
    pq.write_table(table, partial)
    os.replace(partial, parquet_path)
    return length


def main(config: DistillDatasetConfig) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    info, tasks = setup_output(config)
    episodes_file = config.out_dir / "meta" / "episodes.jsonl"
    episodes = read_jsonl(episodes_file)
    converted = {row["source"] for row in episodes}

    for npz_path in sorted(config.episodes_dir.glob("*.npz")):
        # Skipped if an earlier run converted it but was stopped before deleting it.
        if npz_path.name not in converted:
            with np.load(npz_path) as data:
                task_name = str(data["task_name"])
                task = tasks[task_name]
                count = sum(row["task_name"] == task_name for row in episodes)
                if count >= info["chunks_size"]:
                    raise ValueError(f"{task_name}: chunk full ({count} episodes)")
                episode_index = task["task_index"] * info["chunks_size"] + count  # chunk = task
                length = write_episode(data, episode_index, info, config.out_dir)
                episodes.append({
                    "episode_index": episode_index,
                    "tasks": [task["task"]],  # the prompt text
                    "length": length,
                    "split": "val" if count < config.val_episodes else "train",
                    "task_name": task_name,
                    "instance_id": str(data["instance_id"]),
                    "source": npz_path.name,
                })
            # The episode counts as written once its row is saved.
            write_atomic(episodes_file, "".join(json.dumps(row) + "\n" for row in episodes))
            logger.info("episode %d <- %s (%d steps)", episode_index, npz_path.name, length)
        npz_path.unlink()

    info["total_episodes"] = len(episodes)
    info["total_frames"] = sum(row["length"] for row in episodes)
    write_atomic(config.out_dir / "meta" / "info.json", json.dumps(info, indent=2))
    logger.info("%d episodes in %s", len(episodes), config.out_dir)


if __name__ == "__main__":
    main(tyro.cli(DistillDatasetConfig))