from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from dromia import config
from dromia.models import cache


def test_v2_cache_validates_content_and_checksums(tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    root = write_cache(tmp_path / "cache", video)
    assert cache.validate_cache(root, video, cfg=config.DromiaConfig()).valid
    with (root / "frames" / "frame_000000.npz").open("ab") as handle:
        handle.write(b"corrupt")
    result = cache.validate_cache(root, video, cfg=config.DromiaConfig())
    assert not result.valid
    assert result.reason == "checksum mismatch: frames/frame_000000.npz"


def test_cache_rejects_legacy_contract(tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    root = tmp_path / "cache"
    write_frame(root / "frames" / "frame_000000.npz")
    (root / "manifest.json").write_text(json.dumps({"format": "dromia_sam31_mlx_v1"}))
    result = cache.validate_cache(root, video, cfg=config.DromiaConfig())
    assert not result.valid
    assert result.reason == "unsupported cache format"


def test_masks_can_be_loaded_lazily(tmp_path: Path) -> None:
    path = tmp_path / "frame_000000.npz"
    write_frame(path)
    frame = cache.load_frame(path, lazy_masks=True, mask_shape=(4, 5))
    assert isinstance(frame.detections[0].mask, cache.LazyNpzMask)
    assert np.asarray(frame.detections[0].mask).shape == (4, 5)


def test_cache_rebuilds_an_old_prefix_and_reuses_complete_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    root = write_cache(tmp_path / "evidence" / "segmentation", video)
    (tmp_path / "models" / "downloads" / "sam3.1-bf16").mkdir(parents=True)
    cfg = config.DromiaConfig(repo_root=tmp_path)
    generated_paths = []

    def generate(params):
        generated_paths.append(params.artifact_root)
        write_cache(params.artifact_root, video, frame_count=2)

    monkeypatch.setattr(cache.sam31_mlx_runner, "run_video", generate)
    for _ in range(2):
        result = cache.ensure_sam_cache(video, cfg=cfg, run_dir=tmp_path, expected_frame_count=2)
        assert result == root
        assert cache.validate_cache(result, video, cfg=cfg, expected_frame_count=2).valid
    assert len(generated_paths) == 1
    assert generated_paths[0] != root


def test_cache_rejects_an_incomplete_rebuild(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    root = write_cache(tmp_path / "evidence" / "segmentation", video)
    (tmp_path / "models" / "downloads" / "sam3.1-bf16").mkdir(parents=True)
    cfg = config.DromiaConfig(repo_root=tmp_path)
    monkeypatch.setattr(
        cache.sam31_mlx_runner,
        "run_video",
        lambda params: write_cache(params.artifact_root, video),
    )
    with pytest.raises(ValueError, match="cache covers 1 of 2 decoded source frames"):
        cache.ensure_sam_cache(video, cfg=cfg, run_dir=tmp_path, expected_frame_count=2)
    assert cache.validate_cache(root, video, cfg=cfg, expected_frame_count=1).valid


def test_cache_checks_embedded_frame_index(tmp_path: Path) -> None:
    video = tmp_path / "video.mp4"
    video.write_bytes(b"video")
    root = write_cache(tmp_path / "cache", video)
    frame = root / "frames" / "frame_000000.npz"
    write_frame(frame, frame_idx=1)
    write_checksums(root, [frame])
    result = cache.validate_cache(root, video, cfg=config.DromiaConfig(), expected_frame_count=1)
    assert not result.valid
    assert result.reason == "embedded frame index mismatch: frame_000000.npz"


def write_cache(root: Path, video: Path, *, frame_count: int = 1) -> Path:
    frames = [root / "frames" / f"frame_{index:06d}.npz" for index in range(frame_count)]
    for index, frame in enumerate(frames):
        write_frame(frame, frame_idx=index)
    cfg = config.DromiaConfig().sam
    payload = {
        "format": "dromia_sam31_mlx_v2",
        "model": cfg.model_id,
        "model_revision": cfg.revision,
        "model_sha256": cfg.model_sha256,
        "prompts": list(cfg.prompts),
        "threshold": cfg.threshold,
        "inference_resolution": cfg.resolution,
        "detect_every": cfg.detect_every,
        "memory_every": cfg.memory_every,
        "memory_mode": cfg.memory_mode,
        "video_sha256": cache.file_sha256(video),
        "complete": True,
        "frames_written": frame_count,
    }
    root.mkdir(exist_ok=True)
    (root / "manifest.json").write_text(json.dumps(payload))
    write_checksums(root, frames)
    return root


def write_checksums(root: Path, frames: list[Path]) -> None:
    entries = [
        f"{hashlib.sha256(frame.read_bytes()).hexdigest()}  {frame.relative_to(root)}\n"
        for frame in frames
    ]
    (root / "checksums.sha256").write_text("".join(entries))


def write_frame(path: Path, *, frame_idx: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        frame_index=np.asarray(frame_idx),
        boxes=np.asarray([[0, 0, 5, 4]], dtype=np.float32),
        masks=np.ones((1, 4, 5), dtype=np.uint8),
        scores=np.asarray([0.9], dtype=np.float32),
        labels=np.asarray(["Runner running"]),
        track_ids=np.asarray([1], dtype=np.int32),
    )
