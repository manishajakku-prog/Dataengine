"""VLM auto-labeling with Gemini and cross-check QA against vehicle telemetry."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from google import genai
from google.genai import types
from PIL import Image
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import Frame, Label, ReviewItem

LABEL_PROMPT = """Analyze this dashcam/autonomous-driving frame and return ONLY a valid JSON object with this exact schema:
{
  "objects": [{"type": "<string, e.g. car, pedestrian, cyclist, truck, cone>", "count": <int>}],
  "weather": "<clear|rain|fog|glare|night|overcast>",
  "ego_state": "<moving|stopped|braking|turning>",
  "hazard": "<none or brief description of road hazard>",
  "confidence": <float between 0.0 and 1.0>
}
Be conservative and honest about confidence."""

STOPPED_STATES = {"stopped", "parked", "stationary", "idling"}
MOVING_STATES = {"moving", "driving", "cruising", "accelerating", "turning"}

_autolabel_lock = threading.Lock()
_autolabel_status: Dict[str, Any] = {
    "status": "idle",
    "total": 0,
    "processed": 0,
    "cached": 0,
    "flagged": 0,
    "message": "Not started",
}


def get_autolabel_status() -> Dict[str, Any]:
    """Return a snapshot of the current auto-labeling progress."""
    with _autolabel_lock:
        return dict(_autolabel_status)


def _update_autolabel_status(**kwargs: Any) -> None:
    with _autolabel_lock:
        _autolabel_status.update(kwargs)


def _label_image_with_gemini(
    client: genai.Client, model_name: str, image_path: Path, max_retries: int = 4
) -> Dict[str, Any]:
    """Call Gemini VLM on a single image with exponential backoff on rate limits."""
    pil_img = Image.open(image_path).convert("RGB")
    delay = 2.0
    last_exc: Optional[Exception] = None

    for attempt in range(max_retries):
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=[pil_img, LABEL_PROMPT],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    temperature=0.1,
                ),
            )
            raw = response.text or "{}"
            parsed = json.loads(raw)
            return {
                "objects": parsed.get("objects", []),
                "weather": str(parsed.get("weather", "clear")).lower(),
                "ego_state": str(parsed.get("ego_state", "unknown")).lower(),
                "hazard": str(parsed.get("hazard", "none") or "none"),
                "confidence": float(parsed.get("confidence", 0.5)),
                "raw_response": raw,
            }
        except Exception as exc:
            last_exc = exc
            msg = str(exc).lower()
            is_retryable = any(
                k in msg
                for k in ("429", "503", "504", "resource_exhausted", "quota", "rate", "unavailable", "deadline")
            )
            if is_retryable and attempt < max_retries - 1:
                time.sleep(delay)
                delay *= 2.0
                continue
            if isinstance(exc, json.JSONDecodeError):
                return {
                    "objects": [],
                    "weather": "unknown",
                    "ego_state": "unknown",
                    "hazard": "none",
                    "confidence": 0.3,
                    "raw_response": str(exc),
                }
            raise

    raise RuntimeError(f"Failed to label {image_path}: {last_exc}")


def evaluate_telemetry_qa(
    label_data: Optional[Dict[str, Any]] = None,
    speed_kmh: Optional[float] = None,
    decel_ms2: Optional[float] = None,
    steering_deg: Optional[float] = None,
    yaw_rate_dps: Optional[float] = None,
    ped_min_dist_m: Optional[float] = None,
    detections: Optional[List[Dict[str, Any]]] = None,
) -> List[str]:
    """Cross-check perception (YOLO detections and/or VLM label) against vehicle kinematics/telemetry.
    
    Supports both:
    1. YOLOv8n object detections for real-time perception QA (hazard_no_brake, stopped_high_speed)
    2. VLM semantic labels when available (or fallback)
    """
    reasons: List[str] = []
    label_data = label_data or {}
    ego_state = str(label_data.get("ego_state", "")).strip().lower()
    hazard = str(label_data.get("hazard", "none") or "none").strip().lower()
    has_conf = "confidence" in label_data
    confidence = float(label_data.get("confidence", 1.0))

    HAZARD_CLASSES = {"person", "bicycle", "car", "motorcycle", "bus", "truck"}

    if speed_kmh is not None:
        # Kinematics rule: speed < 1 km/h but marked/inferred moving
        if speed_kmh < 1.0:
            if ego_state in MOVING_STATES or not ego_state:
                reasons.append(f"Vehicle stationary (speed < 1 km/h: {speed_kmh}) but expected moving")

        # Telemetry rule: Close pedestrian radar/proximity without braking
        if ped_min_dist_m is not None and ped_min_dist_m < 12.0 and speed_kmh > 25.0:
            if decel_ms2 is None or decel_ms2 < 1.0:
                reasons.append(
                    f"Pedestrian detected close ({ped_min_dist_m}m < 12m) at {speed_kmh} km/h with no braking"
                )

        # 1. Perception QA via YOLO detections (without requiring VLM)
        if detections is not None:
            # Hazard in lower-center forward path without braking
            lower_center_hazards = [
                d for d in detections
                if d.get("cls") in HAZARD_CLASSES
                and d.get("y2", 0.0) >= 0.50
                and 0.20 <= d.get("cx", 0.5) <= 0.80
            ]
            if lower_center_hazards and speed_kmh >= 30.0:
                if decel_ms2 is None or decel_ms2 < 0.4:
                    obj_name = lower_center_hazards[0].get("cls", "obstacle")
                    reasons.append(
                        f"YOLO hazard ({obj_name}) detected in forward path at {speed_kmh:.1f} km/h with low braking (decel {decel_ms2} m/s²)"
                    )

            # Stopped / high speed mismatch: lead vehicle closely obstructing path at cruising speed
            close_lead_vehicles = [
                d for d in detections
                if d.get("cls") in {"car", "truck", "bus"}
                and d.get("y2", 0.0) >= 0.65
                and 0.25 <= d.get("cx", 0.5) <= 0.75
            ]
            if close_lead_vehicles and speed_kmh >= 20.0:
                if decel_ms2 is None or decel_ms2 < 0.4:
                    lead_cls = close_lead_vehicles[0].get("cls", "vehicle")
                    reasons.append(
                        f"YOLO lead vehicle ({lead_cls}) close in path at {speed_kmh:.1f} km/h with low braking"
                    )

        # 2. VLM-based perception rules (fallback or when VLM is used)
        if ego_state in STOPPED_STATES and speed_kmh > 5.0:
            reasons.append(f"VLM says stopped ('{ego_state}') but speed > 5 km/h ({speed_kmh})")
        if ego_state in MOVING_STATES and speed_kmh < 1.0:
            # Avoid duplicate if already caught
            if not any("speed < 1 km/h" in r for r in reasons):
                reasons.append(f"VLM says moving ('{ego_state}') but speed < 1 km/h ({speed_kmh})")
        if detections is None and hazard not in {"", "none", "null", "n/a"} and speed_kmh > 20.0:
            if decel_ms2 is None or decel_ms2 < 1.0:
                reasons.append(
                    f"Hazard '{hazard}' seen at {speed_kmh} km/h with no braking (decel {decel_ms2} m/s²)"
                )

    if ego_state in STOPPED_STATES and (
        (steering_deg is not None and abs(steering_deg) > 25.0)
        or (yaw_rate_dps is not None and abs(yaw_rate_dps) > 15.0)
    ):
        reasons.append(
            f"VLM says stopped but kinematics show active steering/yaw ({steering_deg}°, {yaw_rate_dps}°/s)"
        )

    if has_conf and confidence < 0.6:
        reasons.append(f"Low VLM confidence ({confidence:.2f} < 0.60)")

    return reasons


def run_autolabel(
    db: Session,
    frame_ids: Optional[List[str]] = None,
    limit: int = 20,
    force: bool = False,
) -> Dict[str, Any]:
    """Run Gemini VLM auto-labeling (with caching) and kinematic telemetry QA."""
    settings = get_settings()
    if not settings.gemini_api_key:
        raise ValueError(
            "GEMINI_API_KEY is not configured. Set it in .env or environment variables."
        )

    client = genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(timeout=25000),
    )

    query = db.query(Frame)
    if frame_ids:
        query = query.filter(Frame.frame_id.in_(frame_ids))
    frames = query.order_by(Frame.id.asc()).limit(max(1, limit)).all()

    _update_autolabel_status(
        status="running",
        total=len(frames),
        processed=0,
        cached=0,
        flagged=0,
        message=f"Labeling {len(frames)} frames...",
    )

    labeled_count = 0
    cached_count = 0
    flagged_count = 0
    errors: List[str] = []

    for frame in frames:
        existing_label = db.query(Label).filter(Label.frame_id == frame.frame_id).first()
        if existing_label and not force:
            label_data = {
                "objects": json.loads(existing_label.objects_json),
                "weather": existing_label.weather,
                "ego_state": existing_label.ego_state,
                "hazard": existing_label.hazard,
                "confidence": existing_label.confidence,
                "raw_response": existing_label.raw_response or "",
            }
            cached_count += 1
        else:
            img_path = Path(frame.file_path)
            if not img_path.exists():
                errors.append(f"Missing image file for {frame.frame_id}")
                continue
            try:
                label_data = _label_image_with_gemini(client, settings.gemini_model, img_path)
            except Exception as exc:
                errors.append(f"{frame.frame_id}: {exc}")
                continue

        flag_reasons = evaluate_telemetry_qa(
            label_data,
            frame.speed_kmh,
            frame.decel_ms2,
            frame.steering_deg,
            frame.yaw_rate_dps,
            frame.ped_min_dist_m,
        )
        is_flagged = len(flag_reasons) > 0

        if existing_label:
            if force:
                existing_label.objects_json = json.dumps(label_data["objects"])
                existing_label.weather = label_data["weather"]
                existing_label.ego_state = label_data["ego_state"]
                existing_label.hazard = label_data["hazard"]
                existing_label.confidence = label_data["confidence"]
                existing_label.raw_response = label_data["raw_response"]
            existing_label.is_approved = not is_flagged
            label_obj = existing_label
        else:
            label_obj = Label(
                frame_id=frame.frame_id,
                objects_json=json.dumps(label_data["objects"]),
                weather=label_data["weather"],
                ego_state=label_data["ego_state"],
                hazard=label_data["hazard"],
                confidence=label_data["confidence"],
                raw_response=label_data["raw_response"],
                is_approved=not is_flagged,
            )
            db.add(label_obj)

        db.flush()

        if is_flagged:
            flagged_count += 1
            existing_review = (
                db.query(ReviewItem)
                .filter(
                    ReviewItem.frame_id == frame.frame_id,
                    ReviewItem.status == "pending",
                )
                .first()
            )
            if existing_review:
                existing_review.flag_reasons_json = json.dumps(flag_reasons)
                existing_review.label_id = label_obj.id
            else:
                db.add(
                    ReviewItem(
                        frame_id=frame.frame_id,
                        label_id=label_obj.id,
                        flag_reasons_json=json.dumps(flag_reasons),
                        status="pending",
                    )
                )

        db.commit()
        labeled_count += 1
        _update_autolabel_status(
            processed=labeled_count,
            cached=cached_count,
            flagged=flagged_count,
            message=f"Processed {labeled_count}/{len(frames)} frames ({cached_count} cached)",
        )

    _update_autolabel_status(
        status="completed",
        total=len(frames),
        processed=labeled_count,
        cached=cached_count,
        flagged=flagged_count,
        message=f"Completed {labeled_count} frames ({cached_count} cached, {flagged_count} flagged).",
    )

    return {
        "processed": labeled_count,
        "cached": cached_count,
        "flagged": flagged_count,
        "approved_automatically": labeled_count - flagged_count,
        "errors": errors,
    }
