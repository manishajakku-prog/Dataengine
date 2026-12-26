"""Offline, image-plane video analysis for the experimental safety prototype."""

from __future__ import annotations

import json
import statistics
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.object_classes import TARGET_CLASSES

SUPPORTED_VIDEO_SUFFIXES = {".avi", ".mkv", ".mov", ".mp4"}
CONFIDENCE_THRESHOLD = 0.25
MAX_TRACK_GAP_SECONDS = 1.0
RISK_HORIZON_SECONDS = 2.0


def has_supported_container_signature(video_path: Path) -> bool:
    """Reject images or arbitrary files renamed with a supported video suffix."""
    with video_path.open("rb") as source:
        header = source.read(12)
    suffix = video_path.suffix.lower()
    if suffix in {".mp4", ".mov"}:
        return len(header) >= 8 and header[4:8] == b"ftyp"
    if suffix == ".avi":
        return len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"AVI "
    if suffix == ".mkv":
        return header.startswith(b"\x1a\x45\xdf\xa3")
    return False


def estimate_candidate_path(frame: np.ndarray) -> Dict[str, Any]:
    """Estimate an image-space corridor only when both road boundaries are visible."""
    height, width = frame.shape[:2]
    if height < 80 or width < 80:
        return {"status": "unavailable", "reason": "Frame is too small to estimate road geometry."}

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    roi_y = int(height * 0.52)
    edges = cv2.Canny(gray[roi_y:, :], 50, 150)
    segments = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi / 180,
        threshold=max(15, int(height * 0.025)),
        minLineLength=max(18, int(width * 0.06)),
        maxLineGap=max(8, int(width * 0.025)),
    )
    if segments is None:
        return {"status": "unavailable", "reason": "No lane or road-edge line segments were detected."}

    y_bottom = height * 0.95
    y_top = height * 0.60
    left_candidates: List[Tuple[float, float]] = []
    right_candidates: List[Tuple[float, float]] = []

    for segment in segments.reshape(-1, 4):
        x1, y1, x2, y2 = (float(value) for value in segment)
        y1 += roi_y
        y2 += roi_y
        if abs(x2 - x1) < 1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        x_bottom = x1 + (y_bottom - y1) * (x2 - x1) / (y2 - y1) if abs(y2 - y1) > 1 else x1
        x_top = x1 + (y_top - y1) * (x2 - x1) / (y2 - y1) if abs(y2 - y1) > 1 else x1
        mean_x = (x1 + x2) / 2
        if slope < -0.35 and mean_x < width * 0.70:
            if width * 0.04 <= x_bottom <= width * 0.78 and width * 0.08 <= x_top <= width * 0.68:
                left_candidates.append((x_bottom, x_top))
        elif slope > 0.35 and mean_x > width * 0.30:
            if width * 0.22 <= x_bottom <= width * 0.96 and width * 0.32 <= x_top <= width * 0.92:
                right_candidates.append((x_bottom, x_top))

    if not left_candidates or not right_candidates:
        return {
            "status": "unavailable",
            "reason": "Both left and right lane or road-edge boundaries are required.",
        }

    left_bottom = statistics.median(item[0] for item in left_candidates)
    left_top = statistics.median(item[1] for item in left_candidates)
    right_bottom = statistics.median(item[0] for item in right_candidates)
    right_top = statistics.median(item[1] for item in right_candidates)
    bottom_width = right_bottom - left_bottom
    top_width = right_top - left_top
    if not (
        width * 0.12 <= bottom_width <= width * 0.90
        and width * 0.06 <= top_width <= width * 0.78
    ):
        return {
            "status": "unavailable",
            "reason": "Detected boundaries do not form a plausible image-space corridor.",
        }

    return {
        "status": "available",
        "coordinate_system": "frame pixels; not calibrated road coordinates",
        "confidence": round(min(1.0, (len(left_candidates) + len(right_candidates)) / 6), 2),
        "points": [
            {"x": (left_bottom + right_bottom) / 2, "y": y_bottom},
            {"x": (left_top + right_top) / 2, "y": y_top},
        ],
        "left_boundary": [{"x": left_bottom, "y": y_bottom}, {"x": left_top, "y": y_top}],
        "right_boundary": [{"x": right_bottom, "y": y_bottom}, {"x": right_top, "y": y_top}],
    }


def _detect_objects(model: Any, frame: np.ndarray) -> List[Dict[str, Any]]:
    results = model.predict(source=frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
    if not results:
        return []

    result = results[0]
    boxes = result.boxes
    if boxes is None or boxes.cls is None or boxes.xyxy is None:
        return []

    names = result.names or {}
    detections: List[Dict[str, Any]] = []
    for box, class_id, confidence in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist()):
        class_name = str(names.get(int(class_id), "")).lower()
        if class_name not in TARGET_CLASSES:
            continue
        detections.append(
            {
                "class_name": class_name,
                "confidence": round(float(confidence), 4),
                "bbox": [round(float(value), 2) for value in box],
            }
        )
    return detections


def _box_iou(first: List[float], second: List[float]) -> float:
    x1 = max(first[0], second[0])
    y1 = max(first[1], second[1])
    x2 = min(first[2], second[2])
    y2 = min(first[3], second[3])
    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union else 0.0


def _update_tracks(
    detections: List[Dict[str, Any]],
    tracks: Dict[str, Dict[str, Any]],
    frame_index: int,
    timestamp_seconds: float,
    width: int,
    height: int,
    next_track_number: int,
) -> int:
    """Greedily associate same-class boxes by overlap and normalized center distance."""
    candidates: List[Tuple[float, int, str]] = []
    frame_diagonal = max(1.0, float(np.hypot(width, height)))
    for detection_index, detection in enumerate(detections):
        x1, y1, x2, y2 = detection["bbox"]
        center = ((x1 + x2) / 2, (y1 + y2) / 2)
        detection["center"] = [round(center[0], 2), round(center[1], 2)]
        for track_id, track in tracks.items():
            if track["class_name"] != detection["class_name"]:
                continue
            previous = track["observations"][-1]
            if timestamp_seconds - previous["timestamp_seconds"] > MAX_TRACK_GAP_SECONDS:
                continue
            previous_box = previous["bbox"]
            previous_center = previous["center"]
            distance = float(np.hypot(center[0] - previous_center[0], center[1] - previous_center[1])) / frame_diagonal
            overlap = _box_iou(detection["bbox"], previous_box)
            if distance <= 0.18 or overlap >= 0.05:
                candidates.append((distance - overlap * 0.25, detection_index, track_id))

    assigned_detections = set()
    assigned_tracks = set()
    for _cost, detection_index, track_id in sorted(candidates):
        if detection_index in assigned_detections or track_id in assigned_tracks:
            continue
        assigned_detections.add(detection_index)
        assigned_tracks.add(track_id)
        detection = detections[detection_index]
        detection["track_id"] = track_id
        tracks[track_id]["observations"].append(
            {
                "frame_index": frame_index,
                "timestamp_seconds": timestamp_seconds,
                "center": detection["center"],
                "bbox": detection["bbox"],
            }
        )

    for detection_index, detection in enumerate(detections):
        if detection_index in assigned_detections:
            continue
        track_id = f"object-{next_track_number:04d}"
        next_track_number += 1
        detection["track_id"] = track_id
        tracks[track_id] = {
            "class_name": detection["class_name"],
            "observations": [
                {
                    "frame_index": frame_index,
                    "timestamp_seconds": timestamp_seconds,
                    "center": detection["center"],
                    "bbox": detection["bbox"],
                }
            ],
        }
    return next_track_number


def _track_velocity(track: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    observations = track["observations"]
    if len(observations) < 2:
        return None
    previous, current = observations[-2:]
    elapsed = current["timestamp_seconds"] - previous["timestamp_seconds"]
    if elapsed <= 0:
        return None
    return (
        (current["center"][0] - previous["center"][0]) / elapsed,
        (current["center"][1] - previous["center"][1]) / elapsed,
    )


def _predicted_track_path(
    detection: Dict[str, Any], track: Dict[str, Any]
) -> Tuple[Optional[Tuple[float, float]], Dict[str, Any]]:
    velocity = _track_velocity(track)
    if velocity is None:
        return None, {
            "track_id": detection["track_id"],
            "class_name": detection["class_name"],
            "status": "unavailable",
            "reason": "At least two timestamped observations are needed to estimate motion.",
            "points": [],
        }

    center_x, center_y = detection["center"]
    vx, vy = velocity
    points = []
    for seconds in (0.0, 0.5, 1.0, 1.5, RISK_HORIZON_SECONDS):
        points.append(
            {
                "x": round(center_x + vx * seconds, 2),
                "y": round(center_y + vy * seconds, 2),
                "seconds_ahead": seconds,
            }
        )
    return velocity, {
        "track_id": detection["track_id"],
        "class_name": detection["class_name"],
        "status": "available",
        "coordinate_system": "frame pixels",
        "horizon_seconds": RISK_HORIZON_SECONDS,
        "points": points,
    }


def _corridor_at_y(path: Dict[str, Any], y: float) -> Optional[Tuple[float, float]]:
    if path.get("status") != "available":
        return None
    left = path["left_boundary"]
    right = path["right_boundary"]
    low_y = min(left[0]["y"], left[1]["y"])
    high_y = max(left[0]["y"], left[1]["y"])
    if y < low_y or y > high_y:
        return None

    def interpolate(points: List[Dict[str, float]]) -> float:
        first, second = points
        delta_y = second["y"] - first["y"]
        if delta_y == 0:
            return first["x"]
        ratio = (y - first["y"]) / delta_y
        return first["x"] + ratio * (second["x"] - first["x"])

    return interpolate(left), interpolate(right)


def evaluate_path_risk(
    detections: List[Dict[str, Any]],
    tracks: Dict[str, Dict[str, Any]],
    candidate_path: Dict[str, Any],
    width: int,
    height: int,
) -> Dict[str, Any]:
    """Project object tracks in image space and estimate overlap with the candidate corridor."""
    predicted_paths = []
    velocities: Dict[str, Optional[Tuple[float, float]]] = {}
    for detection in detections:
        track_id = detection["track_id"]
        velocity, projected_path = _predicted_track_path(detection, tracks[track_id])
        velocities[track_id] = velocity
        predicted_paths.append(projected_path)

    if candidate_path.get("status") != "available":
        return {
            "level": "unknown",
            "risk_score": None,
            "warning": False,
            "reasons": [candidate_path.get("reason", "Candidate path geometry is unavailable.")],
            "conflicts": [],
            "predicted_paths": predicted_paths,
        }

    if not detections:
        return {
            "level": "low",
            "risk_score": 0,
            "warning": False,
            "reasons": ["No supported vehicle or pedestrian detections in this frame."],
            "conflicts": [],
            "predicted_paths": [],
        }

    conflicts: List[Dict[str, Any]] = []
    missing_motion = []
    already_in_corridor = []
    for detection in detections:
        track_id = detection["track_id"]
        velocity = velocities[track_id]
        if velocity is None:
            missing_motion.append(track_id)
            continue

        x1, y1, x2, y2 = detection["bbox"]
        center_x, center_y = detection["center"]
        corridor = _corridor_at_y(candidate_path, min(max(center_y, height * 0.60), height * 0.95))
        if corridor and x2 >= corridor[0] and x1 <= corridor[1]:
            already_in_corridor.append(track_id)
            continue

        vx, vy = velocity
        for step in range(1, int(RISK_HORIZON_SECONDS / 0.25) + 1):
            seconds = step * 0.25
            predicted_x = center_x + vx * seconds
            predicted_y = center_y + vy * seconds
            if predicted_y + (y2 - y1) / 2 < height * 0.60 or predicted_y - (y2 - y1) / 2 > height * 0.95:
                continue
            predicted_box_left = predicted_x - (x2 - x1) / 2
            predicted_box_right = predicted_x + (x2 - x1) / 2
            predicted_corridor = _corridor_at_y(
                candidate_path, min(max(predicted_y, height * 0.60), height * 0.95)
            )
            if predicted_corridor and (
                predicted_box_right >= predicted_corridor[0]
                and predicted_box_left <= predicted_corridor[1]
            ):
                conflicts.append(
                    {
                        "track_id": track_id,
                        "class_name": detection["class_name"],
                        "seconds_ahead": seconds,
                    }
                )
                break

    if conflicts:
        earliest = min(conflicts, key=lambda item: item["seconds_ahead"])
        level = "high" if earliest["seconds_ahead"] <= 0.75 else "medium"
        risk_score = max(
            10,
            min(
                95,
                int(
                    round(
                        100
                        * (1 - earliest["seconds_ahead"] / (RISK_HORIZON_SECONDS + 0.25))
                    )
                ),
            ),
        )
        reasons = [
            "A tracked image-plane trajectory projects into the candidate corridor.",
            "No object distance, depth, ego speed, or time-to-collision is inferred.",
        ]
        if missing_motion or already_in_corridor:
            reasons.append("Some visible objects lack a reliable motion or separation estimate.")
        return {
            "level": level,
            "risk_score": risk_score,
            "warning": True,
            "reasons": reasons,
            "conflicts": conflicts,
            "predicted_paths": predicted_paths,
        }

    if missing_motion or already_in_corridor:
        reasons = []
        if missing_motion:
            reasons.append("Motion needs at least two timestamped observations for: " + ", ".join(missing_motion))
        if already_in_corridor:
            reasons.append(
                "An object already overlaps the candidate corridor; image-only video cannot establish its depth or separation."
            )
        return {
            "level": "unknown",
            "risk_score": None,
            "warning": False,
            "reasons": reasons,
            "conflicts": [],
            "predicted_paths": predicted_paths,
        }

    return {
        "level": "low",
        "risk_score": 0,
        "warning": False,
        "reasons": ["No tracked image-plane trajectory overlaps the candidate corridor within 2 seconds."],
        "conflicts": [],
        "predicted_paths": predicted_paths,
    }


def upgrade_saved_analysis(analysis: Dict[str, Any]) -> bool:
    """Add projected paths and heuristic risk scores to older saved result files."""
    frames = analysis.get("frames", [])
    requires_upgrade = analysis.get("analysis_version", 1) < 2 or any(
        "predicted_paths" not in frame.get("risk", {})
        or "risk_score" not in frame.get("risk", {})
        for frame in frames
    )
    if not requires_upgrade:
        return False

    tracks_by_id = {track["track_id"]: track for track in analysis.get("tracks", [])}
    width = int(analysis.get("frame_width", 0))
    height = int(analysis.get("frame_height", 0))
    warning_events = []
    previous_warning = False

    for frame in frames:
        frame_index = int(frame["frame_index"])
        detections = []
        frame_tracks = {}
        for saved_detection in frame.get("detections", []):
            bbox = saved_detection.get("bbox", [])
            track_id = saved_detection.get("track_id")
            if not track_id or len(bbox) != 4:
                continue
            track = tracks_by_id.get(track_id, {})
            history = [
                observation
                for observation in track.get("observations", [])
                if int(observation.get("frame_index", -1)) <= frame_index
            ]
            frame_tracks[track_id] = {
                "class_name": saved_detection["class_name"],
                "observations": history,
            }
            x1, y1, x2, y2 = (float(value) for value in bbox)
            detections.append(
                {
                    "track_id": track_id,
                    "class_name": saved_detection["class_name"],
                    "bbox": bbox,
                    "center": [(x1 + x2) / 2, (y1 + y2) / 2],
                }
            )

        frame["risk"] = evaluate_path_risk(
            detections,
            frame_tracks,
            frame.get("candidate_path", {"status": "unavailable"}),
            width,
            height,
        )
        if frame["risk"]["warning"] and not previous_warning:
            warning_events.append(
                {
                    "timestamp_seconds": frame["timestamp_seconds"],
                    "frame_index": frame_index,
                    "level": frame["risk"]["level"],
                    "track_ids": sorted(
                        {item["track_id"] for item in frame["risk"]["conflicts"]}
                    ),
                }
            )
        previous_warning = frame["risk"]["warning"]

    analysis["analysis_version"] = 2
    analysis["warning_events"] = warning_events
    return True


def analyze_video(video_path: Path, analysis_id: str, original_filename: str) -> Dict[str, Any]:
    """Run YOLO frame by frame and persist detections, tracks, and image-plane estimates."""
    from app.config import get_settings
    from app.synthetic import get_yolo_model

    settings = get_settings()
    if not has_supported_container_signature(video_path):
        raise ValueError(
            "File contents do not match a supported video container; use a valid MP4, MOV, AVI, or MKV."
        )
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("The uploaded video could not be decoded. Check its codec and file contents.")

    fps = float(capture.get(cv2.CAP_PROP_FPS))
    reported_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if not np.isfinite(fps) or fps < 0.1:
        capture.release()
        raise ValueError("Video frame-rate metadata is missing or invalid; reliable timestamps cannot be created.")
    if reported_frames > 0 and reported_frames / fps > settings.video_max_duration_seconds:
        capture.release()
        raise ValueError(
            f"Video exceeds the {settings.video_max_duration_seconds}-second duration limit."
        )

    frames: List[Dict[str, Any]] = []
    tracks: Dict[str, Dict[str, Any]] = {}
    next_track_number = 1
    width = 0
    height = 0
    model = get_yolo_model()
    max_frames = int(settings.video_max_duration_seconds * fps) + 1
    try:
        while True:
            success, image = capture.read()
            if not success:
                break
            frame_index = len(frames)
            if frame_index >= max_frames:
                raise ValueError(
                    f"Video exceeds the {settings.video_max_duration_seconds}-second duration limit."
                )
            height, width = image.shape[:2]
            timestamp_seconds = frame_index / fps
            detections = _detect_objects(model, image)
            next_track_number = _update_tracks(
                detections, tracks, frame_index, timestamp_seconds, width, height, next_track_number
            )
            candidate_path = estimate_candidate_path(image)
            risk = evaluate_path_risk(detections, tracks, candidate_path, width, height)
            for detection in detections:
                velocity = _track_velocity(tracks[detection["track_id"]])
                detection["velocity_px_per_second"] = (
                    {"x": round(velocity[0], 2), "y": round(velocity[1], 2)}
                    if velocity is not None
                    else None
                )
                detection.pop("center", None)
            frames.append(
                {
                    "frame_index": frame_index,
                    "timestamp_seconds": round(timestamp_seconds, 3),
                    "detections": detections,
                    "candidate_path": candidate_path,
                    "risk": risk,
                }
            )
    finally:
        capture.release()

    if not frames:
        raise ValueError("No decodable video frames were found.")

    track_summaries = []
    for track_id, track in tracks.items():
        track_summaries.append(
            {
                "track_id": track_id,
                "class_name": track["class_name"],
                "observations": track["observations"],
                "velocity_px_per_second": (
                    {
                        "x": round(_track_velocity(track)[0], 2),
                        "y": round(_track_velocity(track)[1], 2),
                    }
                    if _track_velocity(track) is not None
                    else None
                ),
            }
        )

    warning_events = []
    previous_warning = False
    for frame in frames:
        is_warning = frame["risk"]["warning"]
        if is_warning and not previous_warning:
            warning_events.append(
                {
                    "timestamp_seconds": frame["timestamp_seconds"],
                    "frame_index": frame["frame_index"],
                    "level": frame["risk"]["level"],
                    "track_ids": sorted({item["track_id"] for item in frame["risk"]["conflicts"]}),
                }
            )
        previous_warning = is_warning

    analysis_folder = settings.video_analysis_dir / analysis_id
    video_file = next(path for path in analysis_folder.iterdir() if path.name.startswith("input."))
    result = {
        "analysis_version": 2,
        "analysis_id": analysis_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "filename": original_filename,
        "video_url": f"/static/video-analysis/{analysis_id}/{video_file.name}",
        "export_url": f"/video-analysis/{analysis_id}/export",
        "model_checkpoint": settings.yolo_model,
        "model_is_experimental": True,
        "frame_width": width,
        "frame_height": height,
        "fps": round(fps, 3),
        "frame_count": len(frames),
        "duration_seconds": round((len(frames) - 1) / fps, 3),
        "coordinate_system": "2D image pixels; no camera calibration, metric distance, or depth",
        "warning_events": warning_events,
        "tracks": track_summaries,
        "frames": frames,
        "limitations": [
            "Offline demonstration only; it does not control a vehicle and is not safety-certified.",
            "Risk levels are image-plane estimates, not predictions that a crash will occur.",
            "Distance, depth, ego speed, and time-to-collision are not estimated from this video.",
            "A candidate path is unavailable whenever both road or lane boundaries are not visible.",
            "YOLO checkpoints trained with model-generated pseudo-labels are experimental.",
        ],
    }
    (analysis_folder / "analysis.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def create_analysis_id() -> str:
    return uuid.uuid4().hex
