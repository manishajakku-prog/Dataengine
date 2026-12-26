"""Routes for system-wide curation, QA, and robustness metrics."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any, Dict

from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.db import Dataset, Frame, Label, ReviewItem, RobustnessResult, get_db
from app.synthetic import VARIATIONS

router = APIRouter(tags=["metrics"])


@router.get("/metrics")
def get_metrics(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Return aggregate metrics for Dashboard KPIs and charts."""
    total_frames = db.query(Frame).count()
    total_datasets = db.query(Dataset).count()
    duplicates_removed = (
        db.query(func.coalesce(func.sum(Dataset.duplicates_removed), 0)).scalar() or 0
    )

    total_labels = db.query(Label).count()
    total_review_items = db.query(ReviewItem).count()
    pending_review = (
        db.query(ReviewItem).filter(ReviewItem.status == "pending").count()
    )
    labels_reviewed = (
        db.query(ReviewItem)
        .filter(ReviewItem.status.in_(["approved", "corrected"]))
        .count()
    )
    flag_rate = (
        round(total_review_items / total_labels, 4) if total_labels > 0 else 0.0
    )

    # Time-of-day distribution
    tod_rows = (
        db.query(Frame.time_of_day, func.count(Frame.id))
        .group_by(Frame.time_of_day)
        .all()
    )
    time_of_day_split = [
        {"name": tod or "unknown", "count": count} for tod, count in tod_rows
    ]

    # Flag reasons breakdown
    reason_counter: Counter[str] = Counter()
    for item in db.query(ReviewItem).all():
        for reason in json.loads(item.flag_reasons_json):
            if "stopped" in reason.lower():
                reason_counter["Stopped vs Speed"] += 1
            elif "moving" in reason.lower():
                reason_counter["Moving vs Zero Speed"] += 1
            elif "hazard" in reason.lower():
                reason_counter["Hazard w/o Braking"] += 1
            elif "confidence" in reason.lower():
                reason_counter["Low VLM Confidence"] += 1
            else:
                reason_counter["Other"] += 1

    flag_reasons = [
        {"reason": k, "count": v} for k, v in reason_counter.items()
    ]

    # Robustness retention per variation (from latest run if present)
    latest_run = (
        db.query(RobustnessResult)
        .order_by(RobustnessResult.created_at.desc())
        .first()
    )
    robustness_by_variation = []
    if latest_run:
        run_rows = (
            db.query(RobustnessResult)
            .filter(RobustnessResult.run_id == latest_run.run_id)
            .all()
        )
        for v in VARIATIONS:
            v_rows = [r for r in run_rows if r.variation == v]
            orig_sum = sum(r.orig_total for r in v_rows)
            var_sum = sum(r.var_total for r in v_rows)
            ret = round(min(1.0, var_sum / orig_sum), 4) if orig_sum > 0 else 1.0
            robustness_by_variation.append(
                {
                    "variation": v,
                    "retention": ret,
                    "is_weak_spot": ret < 0.70,
                }
            )

    return {
        "total_frames": total_frames,
        "duplicates_removed": int(duplicates_removed),
        "datasets_curated": total_datasets,
        "total_labels": total_labels,
        "pending_review": pending_review,
        "labels_reviewed": labels_reviewed,
        "flag_rate": flag_rate,
        "time_of_day_split": time_of_day_split,
        "flag_reasons": flag_reasons,
        "robustness_by_variation": robustness_by_variation,
    }
