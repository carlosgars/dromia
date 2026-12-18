"""Compare live and replay representation of absent runners on the same v5 caches.

Isolate row presence. Keep identical pose, video timebase, calibration, mask outlines
and label scope in both paths. No inference and no changes to any original runs.
"""

import csv
import hashlib
import json
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from dromia import calibration, config, temporal_calibration, timebase
from dromia.gait import analysis as ga
from dromia.models import cache
from dromia.pipeline import auto_pose_repair as repair
from dromia.pipeline import runner as pipeline
from dromia.pipeline.temporal_biomechanics import decode_temporal_biomechanics


def chronological_match(
    reference_times_ms: Sequence[float],
    prediction_times_ms: Sequence[float],
    *,
    window_ms: float = 250,
) -> list[tuple[int, int]]:
    """Maximise chronological matches, then minimise total landing-time error."""

    refs = list(reference_times_ms)
    preds = list(prediction_times_ms)
    counts = np.zeros((len(refs) + 1, len(preds) + 1), dtype=np.int32)
    costs = np.full((len(refs) + 1, len(preds) + 1), np.inf, dtype=np.float64)
    costs[0, :] = 0.0
    costs[:, 0] = 0.0
    actions = np.full((len(refs) + 1, len(preds) + 1), "", dtype="U1")
    for i in range(1, len(refs) + 1):
        for j in range(1, len(preds) + 1):
            candidates = [
                (int(counts[i - 1, j]), float(costs[i - 1, j]), "R"),
                (int(counts[i, j - 1]), float(costs[i, j - 1]), "P"),
            ]
            difference = abs(float(refs[i - 1]) - float(preds[j - 1]))
            if difference <= window_ms:
                candidates.append(
                    (
                        int(counts[i - 1, j - 1]) + 1,
                        float(costs[i - 1, j - 1]) + difference,
                        "M",
                    )
                )
            count, cost, action = max(candidates, key=lambda item: (item[0], -item[1]))
            counts[i, j], costs[i, j], actions[i, j] = count, cost, action
    matches = []
    i, j = len(refs), len(preds)
    while i and j:
        action = actions[i, j]
        if action == "M":
            matches.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif action == "R":
            i -= 1
        else:
            j -= 1
    return list(reversed(matches))


def _load_calibrated_timebase(
    run_dir: Path,
    target_fps: float = 240.0,
) -> timebase.VideoTimebase:
    """Load video timebase ensuring all temporal calculations reflect target acquisition rate."""

    timing = timebase.VideoTimebase.model_validate_json(
        (run_dir / "timebase.json").read_text(encoding="utf-8")
    )
    if timing.real_world_fps != target_fps or (
        timing.source_fps != target_fps and not timing.real_world_timing_resolved
    ):
        timing = temporal_calibration.calibrate_timebase(timing, target_fps)
    return timing


BASE = Path("evaluation/pipeline_freeze/v5")
REFERENCE = Path("evaluation/paper_experiments/v2/reference/normalised/gait_events_footstrike.csv")
MS = 1000 / 240


def outlines(run, indices, ids):
    """Stream each assigned frame once using the production outline extractor."""
    lookup = {
        (r["frame_idx"], r["runner_id"], r["side"]): r
        for r in json.loads((run / "shoes/shoe_assignments.json").read_text())
    }
    root = Path(json.loads((run / "manifest.json").read_text())["sam_cache_dir"])
    for t in indices.tolist():
        records = [(int(i), s, lookup.get((t, i, s), {})) for i in ids for s in ga.SIDES]
        masks = {}
        if any(r.get("shoe_obj_id") is not None for i, s, r in records):
            sam = cache.load_frame(root / "frames" / f"frame_{t:06}.npz")
            assert sam.frame_idx == t
            masks = {d.obj_id: d.mask for d in sam.shoes}
        for i, s, r in records:
            mask = masks.get(r.get("shoe_obj_id"))
            curve = np.empty((0, 2), np.float32)
            width = 0
            if mask is not None:
                width = mask.shape[1]
                curve = ga.lower_curve(mask)
            yield ga.ShoeOutline(t, i, s, r.get("score", 0.0), curve, width)


def simplified_pose(run, pose, boxes, cfg):
    with np.load(run / "posterior/posterior_pose.npz") as data:
        quality = pipeline.posterior_quality(
            data["posterior_peak_probability"], data["posterior_entropy"]
        )
    flags, reasons = repair.detect_unstable_intervals(pose, boxes, quality, cfg)
    flags, reasons = repair.coalesce_incompatible_bilateral_intervals(
        pose, boxes, flags, reasons, cfg
    )
    result = repair.repair_pose(
        pose, boxes, None, cfg, detected_flags=flags, detected_reasons=reasons
    )
    result = repair.enforce_final_step_bound(result, boxes, cfg)
    assert not np.any(result.method == repair.METHOD_TRACKER)
    assert not np.any(np.isfinite(pose).all(-1) & ~np.isfinite(result.keypoints_xy).all(-1))
    return result.keypoints_xy


def compare():
    cv2.setNumThreads(1)
    contract = json.loads((BASE / "configurations/final_frozen_configuration.json").read_text())
    assert (
        hashlib.sha256(REFERENCE.read_bytes()).hexdigest() == contract["gait_reference"]["sha256"]
    )
    with REFERENCE.open(encoding="utf-8-sig") as file:
        refs = [
            r
            for r in csv.DictReader(file)
            if r["include_event_timing"] == "True" and r["event_observable"] == "true"
        ]
    assert len(refs) == 58
    groups = defaultdict(list)
    for r in refs:
        groups[r["run_id"], int(r["runner_id"]), r["side"]].append(r)
    cfg = config.DromiaConfig().journal_profile()
    totals = defaultdict(dict)
    extra = defaultdict(int)
    changed = defaultdict(list)
    changed_frames = defaultdict(int)
    for source in contract["source_runs"]:
        run = Path("runs/pipeline_freeze_v2") / source["source_run_id"]
        ref_run = source["reference_run_id"]
        requested = {k[1] for k in groups if k[0] == ref_run}
        with (
            np.load(run / "pose/pose_observations.npz") as obs,
            np.load(BASE / "predictions/repair_replays" / run.name / "R1.npz") as frozen,
        ):
            for axis in ("object_ids", "frame_indices"):
                np.testing.assert_array_equal(obs[axis], frozen[axis])
            selected = np.isin(obs["object_ids"], list(requested))
            ids = obs["object_ids"][selected]
            assert set(ids) == requested
            frames = obs["frame_indices"]
            boxes = obs["bboxes_xyxy"]
            identity = decode_temporal_biomechanics(
                frozen["pmpose_decoded_xy"], boxes, cfg.temporal_biomechanics
            )
            np.testing.assert_array_equal(identity.state_path, frozen["identity_state"])
            np.testing.assert_array_equal(identity.corrected_xy, frozen["identity_corrected_xy"])
            print("Identity verified", run.name, len(obs["object_ids"]))
            simple = simplified_pose(
                run, frozen["identity_corrected_xy"], boxes, cfg.auto_pose_repair
            )[:, selected]
            full = frozen["repaired_xy"][:, selected]
        dense = list(outlines(run, frames, ids))
        keys = {
            (a["frame_idx"], a["runner_id"], a["side"])
            for a in json.loads((run / "shoes/shoe_assignments.json").read_text())
        }
        sparse = [a for a in dense if (a.frame_idx, a.runner_id, a.side) in keys]
        timing = _load_calibrated_timebase(run)
        cal = calibration.load_ground_calibration(run) or calibration.load_ground_calibration(
            Path("runs") / ref_run
        )
        for label, pose, settings in (
            ("R1", full, config.GaitAnalysisConfig()),
            ("journal", simple, cfg.gait_analysis),
        ):
            dense_result = {}
            for mode, shoes in (("replay", dense), ("live-layout", sparse)):
                result = ga.analyze_gait(
                    frame_indices=frames,
                    object_ids=ids,
                    pose_xy=pose,
                    bboxes_xyxy=boxes[:, selected],
                    shoe_assignments=shoes,
                    fps=240,
                    cfg=settings,
                    timebase=timing,
                    calibration=cal,
                )["runners"]
                if mode == "replay":
                    dense_result = result
                for runner, rp in result.items():

                    def signature(payload):
                        return [
                            (e["side"], e["landing_frame"], e["takeoff_frame"], e["foot_strike"])
                            for e in payload["events"]
                        ]

                    if signature(rp) != signature(dense_result[runner]):
                        changed[label].append(int(runner))
                    changed_frames[label] += sum(
                        x[side + "_contact"] != y[side + "_contact"]
                        for x, y in zip(rp["frames"], dense_result[runner]["frames"], strict=True)
                        for side in ga.SIDES
                    )
                    for side in ga.SIDES:
                        key = ref_run, int(runner), side
                        if key not in groups:
                            continue
                        ordered = sorted(groups[key], key=lambda r: int(r["landing_source_frame"]))
                        events = sorted(
                            [
                                e
                                for e in rp["events"]
                                if e["side"] == side and e["landing_frame"] is not None
                            ],
                            key=lambda e: e["landing_frame"],
                        )
                        pairs = chronological_match(
                            [int(r["landing_source_frame"]) * MS for r in ordered],
                            [e["landing_frame"] * MS for e in events],
                            window_ms=250,
                        )
                        extra[label, mode] += len(events) - len(pairs)
                        for i, j in pairs:
                            ref, event = ordered[i], events[j]
                            start, end = event["landing_frame"], event["takeoff_frame"]
                            delta = (
                                None
                                if end is None
                                else (
                                    end
                                    - start
                                    - int(ref["takeoff_source_frame"])
                                    + int(ref["landing_source_frame"])
                                )
                                * MS
                            )
                            totals[label, mode][ref["reference_event_id"]] = (
                                start,
                                end,
                                delta,
                                event["foot_strike"] == ref["footstrike_reference"],
                            )
    print("References", len(refs), "task views", len({r["task_id"] for r in refs}))
    for label in ("R1", "journal"):
        print(
            label,
            "runners with altered event lists",
            changed[label],
            "different side/frame contacts",
            changed_frames[label],
        )
        both = []
        for mode in ("replay", "live-layout"):
            m = totals[label, mode]
            both.append(m)
            d = [abs(row[2]) for row in m.values() if row[2] is not None]
            print(
                label,
                mode,
                "matched",
                len(m),
                "extra within groups",
                extra[label, mode],
                "complete",
                len(d),
                "duration MAE ms",
                round(float(np.mean(d)), 3),
                "strike correct",
                sum(row[3] for row in m.values()),
            )
        for k in sorted(both[0].keys() | both[1].keys()):
            if both[0].get(k) != both[1].get(k):
                print(k, "replay vs live-layout", *[x.get(k) for x in both])
    for mode in ("replay", "live-layout"):
        a, b = totals["R1", mode], totals["journal", mode]
        common = [k for k in a.keys() & b.keys() if a[k][2] is not None and b[k][2] is not None]
        print(
            mode,
            len(common),
            "shared complete MAE ms R1 / journal",
            *[round(float(np.mean([abs(m[k][2]) for k in common])), 3) for m in (a, b)],
        )


if __name__ == "__main__":
    compare()
