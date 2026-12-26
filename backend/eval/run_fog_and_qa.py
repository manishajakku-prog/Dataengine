"""Step 1 & 2: Full-dataset QA evaluation (300 frames) and Fog augmentation visual/stats check."""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.autolabel import evaluate_telemetry_qa
from app.config import get_settings
from app.db import Frame, SessionLocal
from app.synthetic import apply_variation


def _evaluate_qa_subset(frames, mismatches, detections_dict=None) -> dict:
    tp = fp = fn = 0
    per_type_total = defaultdict(int)
    per_type_caught = defaultdict(int)

    for f in frames:
        m_type = mismatches.get(f.frame_id)
        if m_type:
            per_type_total[m_type] += 1

        dets = detections_dict.get(f.frame_id) if detections_dict else None
        nominal_vlm = {"ego_state": "moving", "hazard": "none", "confidence": 0.90}
        flags = evaluate_telemetry_qa(
            label_data=nominal_vlm,
            speed_kmh=f.speed_kmh,
            decel_ms2=f.decel_ms2,
            steering_deg=f.steering_deg,
            yaw_rate_dps=f.yaw_rate_dps,
            ped_min_dist_m=f.ped_min_dist_m,
            detections=dets,
        )
        predicted_flag = len(flags) > 0

        if predicted_flag and m_type:
            tp += 1
            per_type_caught[m_type] += 1
        elif predicted_flag and not m_type:
            fp += 1
        elif not predicted_flag and m_type:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    all_keys = sorted(set(list(per_type_total.keys()) + ["close_ped_no_brake", "hazard_no_brake", "moving_zero_speed", "stopped_high_speed"]))
    per_type = {
        k: {
            "total": per_type_total[k],
            "caught": per_type_caught[k],
            "recall": round(per_type_caught[k] / per_type_total[k], 4) if per_type_total[k] > 0 else 0.0,
        }
        for k in all_keys
        if per_type_total[k] > 0
    }

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "per_mismatch_type": per_type,
    }


def run_qa_all_frames(db, gt_path: Path) -> dict:
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    mismatches = gt.get("mismatches", {})
    frames = db.query(Frame).order_by(Frame.id.asc()).all()

    boxes_path = Path(__file__).resolve().parent / "yolo_boxes_300.json"
    detections_dict = {}
    if boxes_path.exists():
        detections_dict = json.loads(boxes_path.read_text(encoding="utf-8"))

    before = _evaluate_qa_subset(frames, mismatches, detections_dict=None)
    after = _evaluate_qa_subset(frames, mismatches, detections_dict=detections_dict)

    return {
        "total_frames": len(frames),
        "injected_mismatches": len(mismatches),
        "before": before,
        "after": after,
        "note": "Mismatches are synthetically injected into kinematics/labels; this measures rule sensitivity against known injected cases, not real-world CAN-bus accuracy.",
    }


def run_fog_check(db, out_png: Path, seed: int = 42) -> dict:
    rng = random.Random(seed)
    frames = db.query(Frame).order_by(Frame.id.asc()).all()
    sample = rng.sample(frames, min(5, len(frames)))

    rows = []
    orig_brightness, orig_contrast = [], []
    fog_brightness, fog_contrast = [], []

    for f in sample:
        img = cv2.imread(f.file_path)
        if img is None:
            continue
        fog_img = apply_variation(img, "fog")

        g_orig = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g_fog = cv2.cvtColor(fog_img, cv2.COLOR_BGR2GRAY)
        orig_brightness.append(float(np.mean(g_orig)))
        orig_contrast.append(float(np.std(g_orig)))
        fog_brightness.append(float(np.mean(g_fog)))
        fog_contrast.append(float(np.std(g_fog)))

        # Resize for compact side-by-side grid
        o_sm = cv2.resize(img, (480, 270))
        f_sm = cv2.resize(fog_img, (480, 270))
        cv2.putText(o_sm, f"Original ({f.frame_id})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(f_sm, f"Fog (mean={np.mean(g_fog):.0f}, std={np.std(g_fog):.0f})", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        rows.append(np.hstack([o_sm, f_sm]))

    if rows:
        grid = np.vstack(rows)
        out_png.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_png), grid)

    mean_fog_b = float(np.mean(fog_brightness))
    mean_fog_c = float(np.mean(fog_contrast))
    mean_orig_b = float(np.mean(orig_brightness))
    mean_orig_c = float(np.mean(orig_contrast))
    washed_out = mean_fog_b > 220.0 or mean_fog_c < (0.30 * mean_orig_c)

    return {
        "orig_mean_brightness": round(mean_orig_b, 2),
        "orig_mean_contrast": round(mean_orig_c, 2),
        "fog_mean_brightness": round(mean_fog_b, 2),
        "fog_mean_contrast": round(mean_fog_c, 2),
        "washed_out": washed_out,
        "image_path": str(out_png),
    }


if __name__ == "__main__":
    settings = get_settings()
    db = SessionLocal()
    try:
        qa = run_qa_all_frames(db, settings.data_dir / "telemetry_ground_truth.json")
        fog = run_fog_check(db, Path(__file__).resolve().parent / "fog_check.png")
        print("QA ALL 300:", json.dumps(qa, indent=2))
        print("FOG CHECK:", json.dumps(fog, indent=2))
    finally:
        db.close()
