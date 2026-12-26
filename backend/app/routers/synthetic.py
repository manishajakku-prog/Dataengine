"""Routes for synthetic weather/sensor augmentation and YOLO robustness testing."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db import Frame, RobustnessResult, get_db
from app.synthetic import VARIATIONS, run_synthetic_robustness_test

router = APIRouter(tags=["synthetic"])


class SyntheticRunRequest(BaseModel):
    """Request body for running synthetic robustness tests on a curated dataset."""

    dataset_name: str = Field(..., min_length=1)
    max_frames: int = Field(10, ge=1, le=50)


@router.post("/synthetic/run")
def run_synthetic(
    payload: SyntheticRunRequest, db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """Generate weather/sensor variations and compute YOLO detection retention."""
    try:
        return run_synthetic_robustness_test(
            db=db, dataset_name=payload.dataset_name, max_frames=payload.max_frames
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Synthetic test failed: {exc}") from exc


@router.get("/synthetic/latest")
def get_latest_synthetic(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Return the most recent synthetic robustness test run, if any."""
    latest = (
        db.query(RobustnessResult)
        .order_by(RobustnessResult.created_at.desc())
        .first()
    )
    if not latest:
        return {"run_id": None, "dataset_name": None, "summary": [], "weak_spots": [], "samples": []}

    rows = (
        db.query(RobustnessResult)
        .filter(RobustnessResult.run_id == latest.run_id)
        .all()
    )

    per_var_orig: Dict[str, int] = {v: 0 for v in VARIATIONS}
    per_var_var: Dict[str, int] = {v: 0 for v in VARIATIONS}
    samples_map: Dict[str, Dict[str, Any]] = {}

    frame_ids = list({r.frame_id for r in rows})
    frames = {
        f.frame_id: f for f in db.query(Frame).filter(Frame.frame_id.in_(frame_ids)).all()
    }

    for r in rows:
        per_var_orig[r.variation] = per_var_orig.get(r.variation, 0) + r.orig_total
        per_var_var[r.variation] = per_var_var.get(r.variation, 0) + r.var_total

        if r.frame_id not in samples_map:
            f = frames.get(r.frame_id)
            samples_map[r.frame_id] = {
                "frame_id": r.frame_id,
                "original_image_url": f"/static/frames/{f.filename}" if f else None,
                "orig_total": r.orig_total,
                "variants": [],
            }
        samples_map[r.frame_id]["variants"].append(
            {
                "variation": r.variation,
                "variant_image_url": r.variant_image_path,
                "orig_total": r.orig_total,
                "var_total": r.var_total,
                "retention": r.retention,
                "is_weak_spot": r.is_weak_spot,
                "orig_counts": json.loads(r.orig_counts_json),
                "var_counts": json.loads(r.var_counts_json),
            }
        )

    summary: List[Dict[str, Any]] = []
    weak_spots: List[str] = []
    for v in VARIATIONS:
        o = per_var_orig[v]
        val = per_var_var[v]
        ret = round(min(1.0, val / o), 4) if o > 0 else 1.0
        is_weak = ret < 0.70
        if is_weak:
            weak_spots.append(v)
        summary.append(
            {
                "variation": v,
                "orig_detections": o,
                "variant_detections": val,
                "retention": ret,
                "is_weak_spot": is_weak,
            }
        )

    return {
        "run_id": latest.run_id,
        "dataset_name": latest.dataset_name,
        "frames_tested": len(samples_map),
        "summary": summary,
        "weak_spots": weak_spots,
        "samples": list(samples_map.values()),
    }
