"""Gait contracts for the journal and minimal contact policies."""

import json

import numpy as np
import pytest

from dromia import config
from dromia.gait import analysis as ga


def test_band_and_adaptive_regions_use_different_evidence():
    frame = ga.ShoeFrame(
        0,
        1,
        "left",
        1,
        [[0, 99], [1, 100], [5, 98], [9, 98]],
        100,
        contact_position=0.75,
        contact_fraction=0.75,
        region_source="extremity",
    )
    journal = config.GaitAnalysisConfig(strike_region="bottom_band")
    assert ga.classify_strike(frame, "right") == ("forefoot", 0.75)
    p, f, branch = ga.strike_region(frame, "right", journal)
    assert p == pytest.approx(0.5 / 9)
    assert (f, branch) == (0.5, "bottom_band")
    assert ga.classify_strike(frame, "left", journal)[1] == pytest.approx(1 - p)
    frame.contact_position = None
    frame.ground_y = 110
    frame.clearance_px = 10
    assert ga.strike_region(frame, "right", config.GaitAnalysisConfig()) == (p, f, "fallback")
    frame.curve = []
    assert ga.classify_strike(frame, "right", journal) == ("not_observed", None)


def item(t, contact, side="left"):
    return ga.ShoeFrame(
        t,
        1,
        side,
        1,
        [[0, 100], [10, 100]],
        100,
        contact=contact,
        observed_contact=contact,
        mask_observed=contact is not None,
        contact_source="direct"
        if contact
        else "unknown"
        if contact is None
        else "observed_non_contact",
        bbox_height=100,
        clearance_px=10 if contact is False else 0,
        ground_y=100,
    )


@pytest.mark.parametrize(
    ("middle", "opposite", "expected"),
    [(False, False, False), (None, False, True), (None, True, None)],
)
def test_unknown_only_gap_preserves_negatives_and_opposing_contacts(middle, opposite, expected):
    track = [item(0, True), item(1, middle), item(2, True), item(1, opposite, "right")]
    ga.stabilize_contacts(
        track, config.GaitAnalysisConfig(gap_policy="unknown_only", min_contact_seconds=0)
    )
    assert track[1].contact is expected
    assert track[1].observed_contact is middle


def test_direct_onset_keeps_takeoff_trim_and_exports_region():
    track = [item(t, 5 <= t <= 20) for t in range(24)]
    for x in track[16:]:
        x.max_y = 95
    cfg = config.GaitAnalysisConfig(landing_policy="direct", strike_region="bottom_band")
    ga.refine_contacts_from_shoe_kinematics(track, cfg, fps=30)
    assert track[4].contact is False and track[5].contact is True
    assert track[16].contact and not track[17].contact
    frames = np.arange(len(track))
    (ev,) = ga.build_contact_events(
        1,
        frames,
        {(x.frame_idx, 1, x.side): x for x in track},
        timing=ga.synthetic_timebase(frames, 30),
        direction="right",
        cfg=cfg,
    )
    assert (ev.landing_frame, ev.takeoff_frame) == (5, 16)
    assert (ev.strike_region_source, ev.strike_region_sample_count) == ("bottom_band", 2)
    assert ev.contact_time_ms == pytest.approx(400)


def test_missing_source_frame_censors_both_fragments():
    frames = np.array([0, 1, 2, 4, 5, 6])
    observations = {(int(t), 1, "left"): item(int(t), bool(0 < t < 6)) for t in frames}
    events = ga.build_contact_events(
        1,
        frames,
        observations,
        timing=ga.synthetic_timebase(frames, 30),
        direction="right",
        cfg=config.GaitAnalysisConfig(),
    )
    # Existing side-specific IDs place censored landings first.
    assert len(events) == 2
    assert {(e.landing_frame, e.takeoff_frame) for e in events} == {(1, None), (None, 5)}
    assert all(e.contact_time_s is None for e in events)


def test_ground_summary_reconstructs_heights_after_round_trip():
    original = ga.GroundLine(0.1, 99, 1, 3, 3, "fit", anchors=((20, 102), (0, 100), (10, 105)))
    shoe = ga.ShoeOutline(0, 1, "left", 1, np.array([[8, 105], [12, 105]], np.float32), 100)
    frames = ga.analyze_shoes(
        [shoe],
        np.array([[[0, 0, 50, 100]]]),
        np.array([0]),
        np.array([1]),
        config.GaitAnalysisConfig(),
        ground_lines={(1, "left"): original},
    )
    data = json.loads(json.dumps(ga.runner_ground_lines(1, frames)))["left"]
    restored = ga.GroundLine.from_summary(data)
    for x in (-5, 0, 5, 10, 20, 25):
        assert original.y_at(x) == restored.y_at(x)
    assert restored.y_at(frames[0].ground_x) == frames[0].ground_y == 105
    data["interpolate"] = False
    assert ga.GroundLine.from_summary(data).y_at(10) == 100


def test_cache_load_respects_requested_frames_and_preserves_explicit_unknowns(
    tmp_path, monkeypatch
):
    (tmp_path / "shoes").mkdir()
    rows = [
        {"frame_idx": 0, "runner_id": 1, "side": "left", "shoe_obj_id": 7, "score": 1.0},
        {"frame_idx": 1, "runner_id": 1, "side": "left", "shoe_obj_id": None, "score": 0.0},
        {"frame_idx": 2, "runner_id": 1, "side": "right", "shoe_obj_id": 8, "score": 0.8},
    ]
    (tmp_path / "shoes" / "shoe_assignments.json").write_text(json.dumps(rows))
    manifest = {
        "run_id": "test",
        "source_video": {"name": "v", "sha256": "v", "path": "v.mp4"},
        "frame_count": 3,
        "accepted_runner_ids": [1],
        "runner_decisions": [],
        "config_fingerprint": "c",
        "model_fingerprints": {},
        "timing": {},
        "artifacts": {"sam_evidence": "cache"},
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setattr(
        ga.sam31_cache,
        "frame_paths",
        lambda _: [
            tmp_path / "frame_000000.npz",
            tmp_path / "frame_000001.npz",
            tmp_path / "frame_000002.npz",
        ],
    )

    def load_frame(_):
        raise AssertionError("No mask should be loaded for an unknown assignment")

    monkeypatch.setattr(ga.sam31_cache, "load_frame", load_frame)
    loaded = ga.load_assignments_from_cache(tmp_path, np.array([1]), np.array([1, 2]))
    assert [(a.frame_idx, a.runner_id, a.side, a.shoe_obj_id, a.mask) for a in loaded] == [
        (1, 1, "left", None, None)
    ]


@pytest.mark.parametrize("kind", ["empty", "border", "tie", "wide", "disconnected"])
def test_cropped_curve_matches_full_frame_component_and_sampling(kind):
    import cv2

    mask = np.zeros((128, 200), np.uint8)
    if kind == "border":
        mask[111:, 174:] = 255
    if kind in ("tie", "disconnected"):
        mask[2:12, 4:14] = 1
        mask[31:41, 101:111] = 1
        if kind == "disconnected":
            mask[41, 105] = 1
    if kind == "wide":
        mask[15:31, 17:190] = 1
        mask[31:50, 20:90] = 1
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    expected = np.empty((0, 2), np.float32)
    if n > 1:
        component = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        y, x = np.where(labels == component)
        expected = np.array([(i, y[x == i].max()) for i in np.unique(x)], np.float32)
        if len(expected) > 80:
            expected = expected[np.linspace(0, len(expected) - 1, 80).astype(int)]
    np.testing.assert_array_equal(ga.lower_curve(mask), expected)


@pytest.mark.parametrize("policy", ["refined", "direct"])
@pytest.mark.parametrize("rows_absent", [True, False])
def test_takeoff_trim_keeps_the_stance_after_an_occlusion(policy, rows_absent):
    track = [item(t, 5 <= t < 50) for t in range(50)]
    track += [] if rows_absent else [item(t, None) for t in range(50, 186)]
    track += [item(t, t <= 220) for t in range(186, 240)]
    for x in track:
        x.max_y = 95 if 46 <= x.frame_idx < 50 else 100 if x.contact else 60
        x.clearance_px = 100 - x.max_y
    cfg = config.GaitAnalysisConfig(landing_policy=policy)
    ga.refine_contacts_from_shoe_kinematics(track, cfg, fps=240)
    contacts = {x.frame_idx for x in track if x.contact}
    assert contacts == set(range(5, 47)) | set(range(186, 221))


def events_with_clearance(track):
    frames = np.array([x.frame_idx for x in track])
    return ga.build_contact_events(
        1,
        frames,
        {(x.frame_idx, 1, x.side): x for x in track if x.contact is not None},
        timing=ga.synthetic_timebase(frames, 240),
        direction="right",
        cfg=config.GaitAnalysisConfig(),
    )


@pytest.mark.parametrize(
    ("clearance", "endpoints"), [(1, (None, None)), (10, (32, 60))], ids=["jitter", "separated"]
)
def test_endpoint_beside_an_occlusion_requires_visible_separation(clearance, endpoints):
    # Hidden for 0-29 and 63-89, with two non-contact frames beside each occlusion.
    track = [item(t, 32 <= t <= 60 if 30 <= t <= 62 else None) for t in range(90)]
    for t in (30, 31, 61, 62):
        track[t].clearance_px = clearance
    (event,) = events_with_clearance(track)
    assert (event.landing_frame, event.takeoff_frame) == endpoints
    assert (event.contact_time_s is None) == (endpoints == (None, None))


def test_fully_observed_low_clearance_flight_keeps_its_endpoints():
    track = [item(t, 40 <= t <= 60 or 90 <= t <= 110) for t in range(150)]
    for x in track:
        x.clearance_px = 0 if x.contact else 1
    events = events_with_clearance(track)
    assert [(e.landing_frame, e.takeoff_frame) for e in events] == [(40, 60), (90, 110)]
