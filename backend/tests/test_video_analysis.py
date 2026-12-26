"""Focused tests for offline video geometry, tracking, and risk estimation."""

from __future__ import annotations

from unittest.mock import patch

import numpy as np

from app.video_analysis import (
    _update_tracks,
    estimate_candidate_path,
    evaluate_path_risk,
    has_supported_container_signature,
    upgrade_saved_analysis,
)


def _candidate_path() -> dict:
    return {
        "status": "available",
        "points": [{"x": 150.0, "y": 190.0}, {"x": 150.0, "y": 120.0}],
        "left_boundary": [{"x": 100.0, "y": 190.0}, {"x": 140.0, "y": 120.0}],
        "right_boundary": [{"x": 200.0, "y": 190.0}, {"x": 160.0, "y": 120.0}],
    }


def test_candidate_path_requires_both_geometric_boundaries() -> None:
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    segments = np.array([[[65, 70, 115, 0]]], dtype=np.int32)

    with patch("app.video_analysis.cv2.HoughLinesP", return_value=segments):
        path = estimate_candidate_path(frame)

    assert path["status"] == "unavailable"
    assert "Both left and right" in path["reason"]


def test_video_container_signature_rejects_jpeg_renamed_as_mp4(tmp_path) -> None:
    video_path = tmp_path / "not-a-video.mp4"
    video_path.write_bytes(b"\xff\xd8\xff" + b"not an mp4")

    assert not has_supported_container_signature(video_path)


def test_video_container_signature_accepts_mp4_file_type_box(tmp_path) -> None:
    video_path = tmp_path / "valid-container.mp4"
    video_path.write_bytes(b"\x00\x00\x00\x18ftypisom")

    assert has_supported_container_signature(video_path)


def test_candidate_path_uses_two_visible_boundaries_in_pixel_space() -> None:
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    segments = np.array([[[65, 70, 115, 0], [235, 70, 185, 0]]], dtype=np.int32)

    with patch("app.video_analysis.cv2.HoughLinesP", return_value=segments):
        path = estimate_candidate_path(frame)

    assert path["status"] == "available"
    assert path["coordinate_system"].startswith("frame pixels")
    assert path["left_boundary"][0]["x"] < path["points"][0]["x"]
    assert path["points"][0]["x"] < path["right_boundary"][0]["x"]


def test_tracking_reuses_id_for_nearby_same_class_detection() -> None:
    tracks = {}
    first = [{"class_name": "car", "bbox": [40, 100, 70, 140]}]
    next_number = _update_tracks(first, tracks, 0, 0.0, 300, 200, 1)
    track_id = first[0]["track_id"]

    second = [{"class_name": "car", "bbox": [44, 100, 74, 140]}]
    _update_tracks(second, tracks, 1, 0.1, 300, 200, next_number)

    assert second[0]["track_id"] == track_id
    assert len(tracks[track_id]["observations"]) == 2


def test_risk_is_unknown_when_track_has_no_motion_history() -> None:
    detection = {
        "track_id": "object-0001",
        "class_name": "person",
        "bbox": [20, 140, 40, 180],
        "center": [30, 160],
    }
    tracks = {
        "object-0001": {
            "class_name": "person",
            "observations": [{"timestamp_seconds": 0.0, "center": [30, 160]}],
        }
    }

    risk = evaluate_path_risk([detection], tracks, _candidate_path(), 300, 200)

    assert risk["level"] == "unknown"
    assert risk["risk_score"] is None
    assert not risk["warning"]
    assert risk["predicted_paths"][0]["status"] == "unavailable"
    assert "at least two timestamped observations" in risk["reasons"][0]


def test_risk_warns_for_projected_motion_into_candidate_corridor() -> None:
    detection = {
        "track_id": "object-0001",
        "class_name": "person",
        "bbox": [60, 140, 80, 180],
        "center": [70, 160],
    }
    tracks = {
        "object-0001": {
            "class_name": "person",
            "observations": [
                {"timestamp_seconds": 0.0, "center": [50, 160]},
                {"timestamp_seconds": 0.25, "center": [70, 160]},
            ],
        }
    }

    risk = evaluate_path_risk([detection], tracks, _candidate_path(), 300, 200)

    assert risk["warning"]
    assert risk["level"] in {"medium", "high"}
    assert 1 <= risk["risk_score"] <= 95
    assert risk["conflicts"][0]["seconds_ahead"] <= 2.0
    projected_path = risk["predicted_paths"][0]
    assert projected_path["status"] == "available"
    assert len(projected_path["points"]) == 5
    assert any("No object distance" in reason for reason in risk["reasons"])


def test_object_projection_is_returned_even_when_candidate_path_is_unavailable() -> None:
    detection = {
        "track_id": "object-0001",
        "class_name": "car",
        "bbox": [20, 140, 40, 180],
        "center": [30, 160],
    }
    tracks = {
        "object-0001": {
            "class_name": "car",
            "observations": [
                {"timestamp_seconds": 0.0, "center": [20, 160]},
                {"timestamp_seconds": 0.25, "center": [30, 160]},
            ],
        }
    }

    risk = evaluate_path_risk(
        [detection],
        tracks,
        {"status": "unavailable", "reason": "Lane boundaries are missing."},
        300,
        200,
    )

    assert risk["level"] == "unknown"
    assert risk["risk_score"] is None
    assert risk["predicted_paths"][0]["status"] == "available"


def test_non_overlapping_projected_track_gets_zero_heuristic_score() -> None:
    detection = {
        "track_id": "object-0001",
        "class_name": "car",
        "bbox": [20, 140, 40, 180],
        "center": [30, 160],
    }
    tracks = {
        "object-0001": {
            "class_name": "car",
            "observations": [
                {"timestamp_seconds": 0.0, "center": [35, 160]},
                {"timestamp_seconds": 0.25, "center": [30, 160]},
            ],
        }
    }

    risk = evaluate_path_risk([detection], tracks, _candidate_path(), 300, 200)

    assert risk["level"] == "low"
    assert risk["risk_score"] == 0
    assert not risk["warning"]


def test_legacy_analysis_is_enriched_from_timestamped_track_history() -> None:
    legacy = {
        "analysis_version": 1,
        "frame_width": 300,
        "frame_height": 200,
        "tracks": [
            {
                "track_id": "object-0001",
                "class_name": "person",
                "observations": [
                    {
                        "frame_index": 0,
                        "timestamp_seconds": 0.0,
                        "center": [50, 160],
                        "bbox": [40, 140, 60, 180],
                    },
                    {
                        "frame_index": 1,
                        "timestamp_seconds": 0.25,
                        "center": [70, 160],
                        "bbox": [60, 140, 80, 180],
                    },
                ],
            }
        ],
        "frames": [
            {
                "frame_index": 0,
                "timestamp_seconds": 0.0,
                "detections": [
                    {
                        "track_id": "object-0001",
                        "class_name": "person",
                        "bbox": [40, 140, 60, 180],
                    }
                ],
                "candidate_path": _candidate_path(),
                "risk": {"level": "unknown", "warning": False, "reasons": [], "conflicts": []},
            },
            {
                "frame_index": 1,
                "timestamp_seconds": 0.25,
                "detections": [
                    {
                        "track_id": "object-0001",
                        "class_name": "person",
                        "bbox": [60, 140, 80, 180],
                    }
                ],
                "candidate_path": _candidate_path(),
                "risk": {"level": "unknown", "warning": False, "reasons": [], "conflicts": []},
            },
        ],
        "warning_events": [],
    }

    changed = upgrade_saved_analysis(legacy)

    assert changed
    assert legacy["analysis_version"] == 2
    assert legacy["frames"][0]["risk"]["predicted_paths"][0]["status"] == "unavailable"
    assert legacy["frames"][1]["risk"]["predicted_paths"][0]["status"] == "available"
    assert legacy["frames"][1]["risk"]["warning"]
    assert legacy["warning_events"][0]["frame_index"] == 1
