"""
Distill dataset writer: recorded .npz episodes -> a dataset the training loader reads.
"""

import json

import numpy as np
from torchcodec.decoders import VideoDecoder

from pi05.data_pipeline.b1k_state_action import read_state_actions
from pi05.data_pipeline.distill_dataset_writer import DistillDatasetConfig, main
from pi05.data_pipeline.prepare_dataset import episode_paths

CAMERAS = ("head", "left_wrist", "right_wrist")
INFO = {
    "chunks_size": 1000,
    "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:08d}.parquet",
    "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:08d}.mp4",
    "total_episodes": 0,
    "total_frames": 0,
}


def write_inputs(tmp_path):
    """
    Reference meta/, a base checkpoint's norm stats, and an empty episodes folder.
    """
    meta = tmp_path / "reference" / "meta"
    meta.mkdir(parents=True)
    (meta / "info.json").write_text(json.dumps(INFO))
    row = {"task_index": 2, "task_name": "turning_on_radio", "task": "Turn on the radio."}
    (meta / "tasks.jsonl").write_text(json.dumps(row) + "\n")

    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    stats = {"mean": [0.0] * 23, "std": [1.0] * 23, "q01": [-1.0] * 23, "q99": [1.0] * 23}
    norm_stats = {"num_frames": 1, "state": stats, "actions": stats}
    (checkpoint / "norm_stats.json").write_text(json.dumps(norm_stats))

    episodes = tmp_path / "episodes"
    episodes.mkdir()
    return DistillDatasetConfig(
        episodes_dir=episodes,
        checkpoint_dir=checkpoint,
        out_dir=tmp_path / "out",
        reference_dir=tmp_path / "reference",
        val_episodes=1,
    )


def record_episode(path, length, rng):
    """
    A fake episode as rollout.py's EpisodeRecorder saves it.
    """
    images = {c: rng.integers(0, 256, (length, 224, 224, 3), dtype=np.uint8) for c in CAMERAS}
    np.savez_compressed(
        path,
        **images,
        proprio=rng.standard_normal((length, 256)).astype(np.float32),
        action=rng.standard_normal((length, 23)).astype(np.float32),
        task_name="turning_on_radio",
        instance_id="7",
    )


def test_distill_dataset_writer(tmp_path):
    config = write_inputs(tmp_path)
    rng = np.random.default_rng(0)
    record_episode(config.episodes_dir / "a.npz", 12, rng)
    record_episode(config.episodes_dir / "b.npz", 15, rng)

    main(config)

    # Two episodes in the task's chunk (task_index 2), first "val", then "train".
    rows = [json.loads(line) for line in open(config.out_dir / "meta" / "episodes.jsonl")]
    assert [row["episode_index"] for row in rows] == [2000, 2001]
    assert [row["split"] for row in rows] == ["val", "train"]
    assert rows[0]["tasks"] == ["Turn on the radio."] and rows[0]["length"] == 12
    assert list(config.episodes_dir.glob("*.npz")) == []  # converted files are deleted

    # Read back exactly as the training loader does: parquet columns and video frames.
    info = json.loads((config.out_dir / "meta" / "info.json").read_text())
    assert info["total_episodes"] == 2 and info["total_frames"] == 27
    parquet, videos = episode_paths(config.out_dir, info, 2001, CAMERAS)
    state, actions = read_state_actions(parquet)
    assert state.shape == (15, 256) and actions.shape == (15, 23)
    for path in videos.values():
        decoder = VideoDecoder(str(path))
        assert len(decoder) == 15 and decoder[14].shape == (3, 224, 224)

    # Norm stats come from the checkpoint unchanged.
    assert (config.out_dir / "norm_stats.json").read_text() == (
        config.checkpoint_dir / "norm_stats.json"
    ).read_text()

    # A later run (interleaved with probing) appends: the next index, a train episode.
    record_episode(config.episodes_dir / "c.npz", 10, rng)
    main(config)
    rows = [json.loads(line) for line in open(config.out_dir / "meta" / "episodes.jsonl")]
    assert [row["episode_index"] for row in rows] == [2000, 2001, 2002]
    assert rows[-1]["split"] == "train"