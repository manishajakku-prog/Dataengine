"""Routes for VLM auto-labeling and viewing generated labels."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.autolabel import get_autolabel_status, run_autolabel
from app.db import Label, SessionLocal, get_db

router = APIRouter(tags=["labels"])


class AutoLabelRequest(BaseModel):
    """Request body for running VLM auto-labeling."""

    frame_ids: Optional[List[str]] = None
    limit: int = Field(15, ge=1, le=200)
    force: bool = False
    background: bool = False


def _run_autolabel_bg(frame_ids: Optional[List[str]], limit: int, force: bool) -> None:
    db = SessionLocal()
    try:
        run_autolabel(db=db, frame_ids=frame_ids, limit=limit, force=force)
    finally:
        db.close()


@router.post("/autolabel/run")
def trigger_autolabel(
    payload: Optional[AutoLabelRequest] = None,
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Run Gemini VLM auto-labeling and telemetry QA cross-checks."""
    req = payload or AutoLabelRequest()
    if req.background:
        background_tasks.add_task(_run_autolabel_bg, req.frame_ids, req.limit, req.force)
        return {"status": "started", "message": "Auto-labeling started in background. Poll /autolabel/status."}
    try:
        return run_autolabel(db=db, frame_ids=req.frame_ids, limit=req.limit, force=req.force)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Auto-labeling failed: {exc}") from exc


@router.get("/autolabel/status")
def autolabel_status() -> Dict[str, Any]:
    """Return current or last auto-labeling progress."""
    return get_autolabel_status()


@router.get("/labels")
def list_labels(
    limit: int = Query(100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List VLM-generated labels."""
    items = db.query(Label).order_by(Label.updated_at.desc()).limit(limit).all()
    return {
        "count": len(items),
        "labels": [
            {
                "id": lb.id,
                "frame_id": lb.frame_id,
                "objects": json.loads(lb.objects_json),
                "weather": lb.weather,
                "ego_state": lb.ego_state,
                "hazard": lb.hazard,
                "confidence": lb.confidence,
                "is_approved": lb.is_approved,
                "updated_at": lb.updated_at.isoformat(),
            }
            for lb in items
        ],
    }
