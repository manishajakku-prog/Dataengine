"""Synthetic scenario augmentation and YOLOv8n robustness evaluation."""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import albumentations as A
import cv2
import numpy as np
from sqlalchemy.orm import Session
from ultralytics import YOLO

from app.config import get_settings
from app.db import Dataset, Frame, RobustnessResult
from app.object_classes import TARGET_CLASSES

VARIATIONS = ["rain", "fog", "glare", "night", "motion_blur"]

_yolo_model: Optional[YOLO] = None
_yolo_lock = threading.Lock()


def get_yolo_model() -> YOLO:
    """Lazy-load and return the singleton YOLOv8n detector."""
    global _yolo_model
    if _yolo_model is None:
        with _yolo_lock:
            if _yolo_model is None:
                settings = get_settings()
                _yolo_model = YOLO(settings.yolo_model)
    return _yolo_model


def apply_variation(img_bgr: np.ndarray, variation: str) -> np.ndarray:
    """Apply a synthetic environmental/sensor degradation to a BGR image."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    h, w = img_rgb.shape[:2]

    try:
        if variation == "rain":
            aug = A.RandomRain(
                slant_range=(-10, 10),
                drop_length=18,
                drop_width=1,
                drop_color=(200, 200, 200),
                blur_value=3,
                brightness_coefficient=0.82,
                p=1.0,
            )
            out_rgb = aug(image=img_rgb)["image"]
        elif variation == "fog":
            aug = A.RandomFog(
                fog_coef_range=(0.45, 0.7),
                alpha_coef=0.12,
                p=1.0,
            )
            out_rgb = aug(image=img_rgb)["image"]
        elif variation == "glare":
            aug = A.RandomSunFlare(
                flare_roi=(0.2, 0.0, 0.8, 0.45),
                num_flare_circles_range=(4, 8),
                src_radius=180,
                p=1.0,
            )
            out_rgb = aug(image=img_rgb)["image"]
        elif variation == "night":
            # Simulate low-light night conditions with cool shift & sensor noise
            dark = img_rgb.astype(np.float32) * 0.30
            dark[:, :, 2] = np.clip(dark[:, :, 2] * 1.18, 0, 255)
            rng = np.random.default_rng(42)
            noise = rng.normal(0, 7.5, dark.shape)
            out_rgb = np.clip(dark + noise, 0, 255).astype(np.uint8)
        elif variation == "motion_blur":
            aug = A.MotionBlur(blur_limit=(11, 17), p=1.0)
            out_rgb = aug(image=img_rgb)["image"]
        else:
            out_rgb = img_rgb
    except Exception:
        # OpenCV deterministic fallback if Albumentations params vary across versions
        if variation == "fog":
            fog_layer = np.full_like(img_rgb, 215)
            out_rgb = cv2.addWeighted(img_rgb, 0.45, fog_layer, 0.55, 0)
        elif variation == "glare":
            overlay = img_rgb.copy()
            cv2.circle(overlay, (w // 2, h // 5), max(40, w // 5), (255, 250, 230), -1)
            out_rgb = cv2.addWeighted(overlay, 0.55, img_rgb, 0.45, 0)
        elif variation == "rain":
            out_rgb = (img_rgb.astype(np.float32) * 0.82).astype(np.uint8)
            rng = np.random.default_rng(7)
            for _ in range(250):
                rx = int(rng.integers(0, w))
                ry = int(rng.integers(0, max(1, h - 20)))
                cv2.line(out_rgb, (rx, ry), (rx - 4, ry + 18), (210, 215, 225), 1)
        elif variation == "motion_blur":
            kernel = np.zeros((13, 13), dtype=np.float32)
            kernel[6, :] = 1.0 / 13.0
            out_rgb = cv2.filter2D(img_rgb, -1, kernel)
        else:
            out_rgb = img_rgb

    return cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)


def count_yolo_detections(model: YOLO, img_bgr: np.ndarray, conf: float = 0.25) -> Dict[str, int]:
    """Run YOLOv8n on an image and return counts for target autonomous-driving classes."""
    counts: Dict[str, int] = {cls: 0 for cls in sorted(TARGET_CLASSES)}
    results = model.predict(source=img_bgr, conf=conf, verbose=False)
    if not results:
        return counts
    res = results[0]
    names = res.names or {}
    if res.boxes is not None and res.boxes.cls is not None:
        for cls_idx in res.boxes.cls.tolist():
            cls_name = str(names.get(int(cls_idx), "")).lower()
            if cls_name in TARGET_CLASSES:
                counts[cls_name] += 1
    return counts


def run_synthetic_robustness_test(
    db: Session,
    dataset_name: str,
    max_frames: int = 12,
) -> Dict[str, Any]:
    """Generate 5 synthetic variations per frame in a dataset and test YOLO retention."""
    settings = get_settings()
    settings.ensure_dirs()

    dataset = db.query(Dataset).filter(Dataset.name == dataset_name).first()
    if not dataset:
        raise ValueError(f"Dataset '{dataset_name}' not found.")

    frame_ids: List[str] = json.loads(dataset.frame_ids_json)[:max_frames]
    frames = db.query(Frame).filter(Frame.frame_id.in_(frame_ids)).all()
    if not frames:
        raise ValueError(f"Dataset '{dataset_name}' has no ingested frames.")

    model = get_yolo_model()
    run_id = uuid.uuid4().hex[:10]
    run_dir = settings.synthetic_dir / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    per_variation_orig: Dict[str, int] = {v: 0 for v in VARIATIONS}
    per_variation_var: Dict[str, int] = {v: 0 for v in VARIATIONS}
    frame_samples: List[Dict[str, Any]] = []

    for frame in frames:
        img_path = Path(frame.file_path)
        if not img_path.exists():
            continue
        orig_bgr = cv2.imread(str(img_path))
        if orig_bgr is None:
            continue

        orig_counts = count_yolo_detections(model, orig_bgr)
        orig_total = sum(orig_counts.values())

        sample_variants: List[Dict[str, Any]] = []
        for variation in VARIATIONS:
            var_dir = run_dir / variation
            var_dir.mkdir(parents=True, exist_ok=True)

            var_bgr = apply_variation(orig_bgr, variation)
            out_path = var_dir / f"{frame.frame_id}.jpg"
            cv2.imwrite(str(out_path), var_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

            var_counts = count_yolo_detections(model, var_bgr)
            var_total = sum(var_counts.values())

            retention = (
                round(min(1.0, var_total / orig_total), 4)
                if orig_total > 0
                else 1.0
            )
            is_weak = retention < settings.weak_spot_retention_threshold

            per_variation_orig[variation] += orig_total
            per_variation_var[variation] += var_total

            rel_url = f"/static/synthetic/{run_id}/{variation}/{frame.frame_id}.jpg"

            db.add(
                RobustnessResult(
                    run_id=run_id,
                    dataset_name=dataset_name,
                    frame_id=frame.frame_id,
                    variation=variation,
                    orig_counts_json=json.dumps(orig_counts),
                    var_counts_json=json.dumps(var_counts),
                    orig_total=orig_total,
                    var_total=var_total,
                    retention=retention,
                    is_weak_spot=is_weak,
                    variant_image_path=rel_url,
                )
            )

            sample_variants.append(
                {
                    "variation": variation,
                    "variant_image_url": rel_url,
                    "orig_total": orig_total,
                    "var_total": var_total,
                    "retention": retention,
                    "is_weak_spot": is_weak,
                    "orig_counts": orig_counts,
                    "var_counts": var_counts,
                }
            )

        frame_samples.append(
            {
                "frame_id": frame.frame_id,
                "original_image_url": f"/static/frames/{frame.filename}",
                "orig_total": orig_total,
                "variants": sample_variants,
            }
        )

    db.commit()

    summary: List[Dict[str, Any]] = []
    weak_spots: List[str] = []
    for variation in VARIATIONS:
        o = per_variation_orig[variation]
        v = per_variation_var[variation]
        ret = round(min(1.0, v / o), 4) if o > 0 else 1.0
        is_weak = ret < settings.weak_spot_retention_threshold
        if is_weak:
            weak_spots.append(variation)
        summary.append(
            {
                "variation": variation,
                "orig_detections": o,
                "variant_detections": v,
                "retention": ret,
                "is_weak_spot": is_weak,
            }
        )

    return {
        "run_id": run_id,
        "dataset_name": dataset_name,
        "frames_tested": len(frame_samples),
        "summary": summary,
        "weak_spots": weak_spots,
        "samples": frame_samples,
    }
