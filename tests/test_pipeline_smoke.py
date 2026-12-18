from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from dromia import config, dto
from dromia.pipeline import runner


class FakePMPoseRunner:
    def __init__(self, _cfg: config.PoseConfig) -> None:
        pass

    def predict(self, _frame: np.ndarray, detection: dto.SamDetection):
        keypoints = np.stack(
            [np.asarray([18.0 + joint, 18.0 + 2 * joint]) for joint in range(17)]
        ).astype(np.float32)
        heatmaps = np.zeros((17, 64, 48), dtype=np.float32)
        heatmaps[:, 32, 24] = 1.0
        observation = dto.PoseObservation(
            frame_idx=detection.frame_idx,
            obj_id=detection.obj_id,
            keypoints_xy=keypoints,
            confidence=np.full(17, 0.9, dtype=np.float32),
            heatmaps=heatmaps,
            heatmap_metadata={
                "heatmap_space": "pmpose_affine_heatmap",
                "heatmap_values": "probability",
                "exact_affine_registration": True,
                "input_center_xy": [40.0, 40.0],
                "input_scale_xy": [80.0, 80.0],
                "input_size_xy": [192, 256],
            },
            crop_xyxy=np.asarray([0, 0, 80, 80], dtype=np.float32),
            bbox_xyxy=detection.bbox_xyxy,
        )
        return observation, None

    def close(self) -> None:
        pass


@pytest.mark.parametrize("profile", ["standard", "journal", "minimal"])
def test_mocked_pipeline_writes_portable_v1_manifest(tmp_path, monkeypatch, profile) -> None:
    video = tmp_path / "tiny.mp4"
    write_video(video)
    cache = tmp_path / "sam"
    write_sam_cache(cache)
    monkeypatch.setattr(runner.sam31_cache, "ensure_sam_cache", lambda *_args, **_kwargs: cache)
    monkeypatch.setattr(runner, "create_pose_runner", FakePMPoseRunner)

    cfg = config.DromiaConfig(
        runs_dir=tmp_path / "runs",
        runners=config.RunnerFilterConfig(
            min_track_frames=1,
            min_track_fraction=0.0,
            min_displacement_fraction=0.0,
            min_mean_score=0.0,
        ),
        gait_analysis=config.GaitAnalysisConfig(draw_debug_video=False),
    )
    if profile != "standard":
        cfg = cfg.journal_profile(minimal=profile == "minimal")
        monkeypatch.setattr(
            runner.postprocess_auto_pose_repair,
            "run_bounded_cotracker",
            lambda **kwargs: pytest.fail("unexpected tracking"),
        )
    manifest = runner.run(video, cfg)
    run_dir = cfg.runs_dir / manifest.run_id
    saved = json.loads((run_dir / "manifest.json").read_text())

    restored = config.DromiaConfig.model_validate_json((run_dir / "config.json").read_text())
    assert restored.gait_analysis.landing_policy == (
        "refined" if profile == "standard" else "direct"
    )
    assert restored.shoe_refinement.enabled == (profile == "standard")
    assert restored.auto_pose_repair.tracker_enabled == (profile == "standard")
    assert saved["schema_version"] == 1
    assert saved["source_video"]["path"].startswith("input/")
    assert saved["accepted_runner_ids"] == [1]
    assert all(not Path(path).is_absolute() for path in saved["artifacts"].values())
    assert str(tmp_path) not in json.dumps(saved)
    with np.load(run_dir / saved["artifacts"]["pose_lineage_npz"]) as lineage:
        assert np.all(~lineage["repair_initial_flags"] | lineage["repair_final_flags"])
    assert (run_dir / saved["artifacts"]["first_pass_pose_npz"]).is_file()
    assert (run_dir / "provenance.json").is_file()


def write_video(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (80, 80))
    for value in (0, 40, 80):
        writer.write(np.full((80, 80, 3), value, dtype=np.uint8))
    writer.release()


def write_sam_cache(root: Path) -> None:
    frames = root / "frames"
    frames.mkdir(parents=True)
    for frame_idx in range(3):
        mask = np.zeros((1, 80, 80), dtype=np.uint8)
        mask[:, 5:75, 5:75] = 1
        np.savez_compressed(
            frames / f"frame_{frame_idx:06d}.npz",
            frame_index=np.asarray(frame_idx),
            boxes=np.asarray([[5, 5, 75, 75]], dtype=np.float32),
            masks=mask,
            scores=np.asarray([0.99], dtype=np.float32),
            labels=np.asarray(["Runner running"]),
            track_ids=np.asarray([1], dtype=np.int32),
        )


def test_incomplete_cache_stops_before_pose(tmp_path, monkeypatch):
    video = tmp_path / "tiny.mp4"
    write_video(video)
    cache = tmp_path / "sam"
    write_sam_cache(cache)
    monkeypatch.setattr(runner.sam31_cache, "ensure_sam_cache", lambda *_args, **_kwargs: cache)
    paths = runner.sam31_cache.frame_paths(cache)
    monkeypatch.setattr(runner.sam31_cache, "frame_paths", lambda _: paths[:1])
    with pytest.raises(ValueError, match="every decoded source frame"):
        runner.run(video, config.DromiaConfig(runs_dir=tmp_path / "runs"))


@pytest.mark.parametrize("profile", ["journal", "minimal"])
def test_profile_cli_preserves_acquisition_rate(monkeypatch, tmp_path, profile):
    from dromia import cli

    def capture(video, cfg):
        assert cfg.gait_analysis.capture_fps_override == 240
        assert cfg.runs_dir == tmp_path
        assert not cfg.auto_pose_repair.tracker_enabled
        assert cfg.gait_analysis.strike_region == "bottom_band"
        assert cfg.temporal_biomechanics.angle_weight == (0 if profile == "minimal" else 0.8)
        return cfg

    monkeypatch.setattr(runner, "run", capture)
    assert (
        cli.main(
            [
                "run",
                "tiny.mp4",
                "--profile",
                profile,
                "--capture-fps",
                "240",
                "--runs-dir",
                str(tmp_path),
            ]
        )
        == 0
    )


def test_grid_quality_uses_per_pose_size():
    entropy = np.asarray([[0.0, np.log(4)], [0.0, 0.0]])
    quality = runner.grid_entropy_quality(entropy, np.asarray([[2, 2], [0, 0]]))
    np.testing.assert_allclose(quality[0], [1, 0], atol=1e-6)
    assert np.isnan(quality[1]).all()


def test_zero_mass_has_no_entropy_in_minimal_only():
    maps = np.zeros((2, 32, 48), np.float32)
    maps[0, 0, 0] = 1
    maps[1] = np.random.default_rng(42).random((32, 48))
    _, peaks, entropy = runner.posterior_probability.decode_maps(maps)
    actual_peaks, actual_entropy = runner.posterior_statistics(maps, "legacy")
    np.testing.assert_array_equal(actual_peaks, peaks)
    np.testing.assert_array_equal(actual_entropy, entropy)
    assert runner.posterior_statistics(maps, "grid_entropy")[1][0] == 0
