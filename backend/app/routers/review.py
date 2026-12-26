"""Routes for the human-in-the-loop QA review queue."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db import Frame, Label, ReviewItem, get_db

router = APIRouter(tags=["review"])


class ReviewResolveRequest(BaseModel):
    """Request body for approving or correcting a flagged label."""

    action: str = Field(..., pattern="^(approve|correct)$")
    objects: Optional[List[Dict[str, Any]]] = None
    weather: Optional[str] = None
    ego_state: Optional[str] = None
    hazard: Optional[str] = None
    reviewer_notes: Optional[str] = None


@router.get("/review")
def list_review_items(
    status: str = Query("pending", description="Filter by status: pending, approved, corrected, all"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Return flagged frames awaiting or completed in human QA review."""
    query = db.query(ReviewItem)
    if status != "all":
        query = query.filter(ReviewItem.status == status)
    items = query.order_by(ReviewItem.created_at.desc()).all()

    results: List[Dict[str, Any]] = []
    for item in items:
        frame = db.query(Frame).filter(Frame.frame_id == item.frame_id).first()
        label = db.query(Label).filter(Label.id == item.label_id).first()
        results.append(
            {
                "id": item.id,
                "frame_id": item.frame_id,
                "image_url": f"/static/frames/{frame.filename}" if frame else None,
                "telemetry": (
                    {"speed_kmh": frame.speed_kmh, "decel_ms2": frame.decel_ms2}
                    if frame
                    else None
                ),
                "label": (
                    {
                        "objects": json.loads(label.objects_json),
                        "weather": label.weather,
                        "ego_state": label.ego_state,
                        "hazard": label.hazard,
                        "confidence": label.confidence,
                        "is_approved": label.is_approved,
                    }
                    if label
                    else None
                ),
                "flag_reasons": json.loads(item.flag_reasons_json),
                "status": item.status,
                "reviewer_notes": item.reviewer_notes,
                "created_at": item.created_at.isoformat(),
                "resolved_at": item.resolved_at.isoformat() if item.resolved_at else None,
            }
        )

    return {"count": len(results), "items": results}


@router.post("/review/{review_id}/resolve")
def resolve_review_item(
    review_id: int,
    payload: ReviewResolveRequest,
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Approve an existing VLM label or apply human corrections."""
    item = db.query(ReviewItem).filter(ReviewItem.id == review_id).first()
    if not item:
        raise HTTPException(status_code=404, detail=f"Review item {review_id} not found.")

    label = db.query(Label).filter(Label.id == item.label_id).first()
    if not label:
        raise HTTPException(status_code=404, detail="Associated label not found.")

    if payload.action == "correct":
        if payload.objects is not None:
            label.objects_json = json.dumps(payload.objects)
        if payload.weather is not None:
            label.weather = payload.weather
        if payload.ego_state is not None:
            label.ego_state = payload.ego_state
        if payload.hazard is not None:
            label.hazard = payload.hazard
        label.confidence = 1.0
        item.status = "corrected"
    else:
        item.status = "approved"

    label.is_approved = True
    item.reviewer_notes = payload.reviewer_notes
    item.resolved_at = datetime.now(timezone.utc)

    db.commit()
    return {
        "id": item.id,
        "frame_id": item.frame_id,
        "status": item.status,
        "resolved_at": item.resolved_at.isoformat(),
    }
