"""Unit tests for telemetry/kinematic QA rules and cosine near-duplicate removal."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.autolabel import evaluate_telemetry_qa
from app.search import detect_and_remove_duplicates


def test_qa_flags_all_mismatch_rules() -> None:
    # 1. Stopped VLM + high speed + hazard w/o braking + close ped + steering + low conf
    flags = evaluate_telemetry_qa(
        label_data={"ego_state": "stopped", "hazard": "pedestrian", "confidence": 0.45},
        speed_kmh=42.0,
        decel_ms2=0.2,
        steering_deg=32.0,
        yaw_rate_dps=18.0,
        ped_min_dist_m=7.5,
    )
    assert len(flags) == 5, f"Expected 5 flags, got {flags}"


def test_qa_clean_consistent_frame() -> None:
    flags = evaluate_telemetry_qa(
        label_data={"ego_state": "moving", "hazard": "none", "confidence": 0.92},
        speed_kmh=48.0,
        decel_ms2=0.4,
        steering_deg=3.0,
        yaw_rate_dps=1.2,
        ped_min_dist_m=30.0,
    )
    assert flags == [], f"Expected no flags, got {flags}"


def test_qa_moving_vlm_with_zero_speed() -> None:
    flags = evaluate_telemetry_qa(
        label_data={"ego_state": "moving", "hazard": "none", "confidence": 0.88},
        speed_kmh=0.0,
        decel_ms2=0.0,
    )
    assert len(flags) == 1
    assert "speed < 1 km/h" in flags[0]


def test_qa_yolo_hazard_no_brake() -> None:
    """YOLO detection in lower-center forward path without braking flags hazard_no_brake."""
    detections = [
        {"cls": "car", "cx": 0.48, "y2": 0.62, "area": 0.04},
        {"cls": "traffic light", "cx": 0.10, "y2": 0.30, "area": 0.005},
    ]
    flags = evaluate_telemetry_qa(
        speed_kmh=45.0,
        decel_ms2=0.15,
        detections=detections,
    )
    assert any("YOLO hazard" in f for f in flags), f"Expected hazard flag, got {flags}"


def test_qa_yolo_stopped_high_speed() -> None:
    """Close lead vehicle in driving path at highway speed without braking triggers QA."""
    detections = [
        {"cls": "truck", "cx": 0.50, "y2": 0.72, "area": 0.08},
    ]
    flags = evaluate_telemetry_qa(
        speed_kmh=35.0,
        decel_ms2=0.1,
        detections=detections,
    )
    assert any("YOLO lead vehicle" in f for f in flags), f"Expected lead vehicle flag, got {flags}"


def test_qa_yolo_clean_safe_driving() -> None:
    """Normal driving: lead car is far away or deceleration is sufficient -> no flags."""
    # Obstacle present but driver is actively braking (decel = 0.8 m/s²)
    detections = [{"cls": "car", "cx": 0.50, "y2": 0.60, "area": 0.03}]
    flags = evaluate_telemetry_qa(
        speed_kmh=42.0,
        decel_ms2=0.8,
        ped_min_dist_m=35.0,
        detections=detections,
    )
    assert flags == [], f"Expected clean QA flags, got {flags}"


def test_dedupe_keeps_sharper_frame() -> None:
    vec_a = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    vec_a_dup = np.array([0.999, 0.01, 0.0], dtype=np.float32)
    vec_b = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    mock_collection = MagicMock()
    mock_collection.get.return_value = {
        "ids": ["f1", "f2", "f3"],
        "embeddings": [vec_a.tolist(), vec_a_dup.tolist(), vec_b.tolist()],
    }

    f1 = MagicMock(frame_id="f1", blur_score=50.0)
    f2 = MagicMock(frame_id="f2", blur_score=140.0)  # sharper duplicate of f1
    f3 = MagicMock(frame_id="f3", blur_score=90.0)

    mock_db = MagicMock()
    mock_db.query.return_value.filter.return_value.all.return_value = [f1, f2, f3]

    with patch("app.search.get_chroma_collection", return_value=mock_collection):
        res = detect_and_remove_duplicates(
            db=mock_db, frame_ids=["f1", "f2", "f3"], similarity_threshold=0.96
        )

    assert res["removed_count"] == 1
    assert "f1" in res["removed"]
    assert set(res["kept"]) == {"f2", "f3"}


if __name__ == "__main__":
    test_qa_flags_all_mismatch_rules()
    test_qa_clean_consistent_frame()
    test_qa_moving_vlm_with_zero_speed()
    test_qa_yolo_hazard_no_brake()
    test_qa_yolo_stopped_high_speed()
    test_qa_yolo_clean_safe_driving()
    test_dedupe_keeps_sharper_frame()
    print("ALL UNIT TESTS PASSED!")
