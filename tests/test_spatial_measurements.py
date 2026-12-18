import numpy as np
import pytest

from dromia import calibration as dromia_calibration
from dromia.gait import analysis as gait_analysis


def test_missing_intermediate_projection_does_not_bridge_step_events():
    events = [
        {"landing_frame": i, "side": side, "landing_contact_point_m": point}
        for i, (side, point) in enumerate(
            [
                ("left", (0.0, 0.0)),
                ("right", None),
                ("left", (2.0, 0.0)),
                ("right", (3.0, 0.0)),
            ]
        )
    ]
    calibration = dromia_calibration.fit_ground_calibration(
        video_sha256="v", image_points_xy=[(0, 0), (4, 0), (4, 6), (0, 6)], validation_error_m=0.0
    )
    result = gait_analysis.spatial_distance_metrics(events, calibration)
    assert [(r["start_frame"], r["end_frame"]) for r in result["steps"]] == [(2, 3)]
    assert [(r["start_frame"], r["end_frame"]) for r in result["strides"]] == [(0, 2)]


def test_angle_uses_stable_atan2_formulation():
    assert gait_analysis.vector_angle_deg(
        np.array([1e100, 0.0]), np.array([0.0, 1e100])
    ) == pytest.approx(90.0)
    assert gait_analysis.joint_angle_deg(
        np.array([1.0, 0.0]), np.zeros(2), np.array([-1.0, 1e-14])
    ) == pytest.approx(180.0)


def test_distance_record_honours_explicit_world_x_axis():
    calibration = dromia_calibration.fit_ground_calibration(
        video_sha256="v", image_points_xy=[(0, 0), (4, 0), (4, 6), (0, 6)], validation_error_m=0.0
    )
    record = gait_analysis.distance_record(
        {"landing_frame": 0, "side": "left", "landing_contact_point_m": (0.0, 0.0)},
        {"landing_frame": 1, "side": "right", "landing_contact_point_m": (0.2, 0.3)},
        calibration,
    )
    assert record["longitudinal_distance_m"] == pytest.approx(0.2)


def test_singular_projection_does_not_create_origin():
    calibration = dromia_calibration.fit_ground_calibration(
        video_sha256="v", image_points_xy=[(0, 0), (4, 0), (4, 6), (0, 6)], validation_error_m=0.0
    ).model_copy(update={"homography": [[1, 0, 0], [0, 1, 0], [1, 0, -1]]})
    assert calibration.project((1, 2)) is None
