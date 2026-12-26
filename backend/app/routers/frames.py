"""Routes for frame ingestion, listing, and semantic search."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, Query
from sqlalchemy.orm import Session

from app.db import Frame, SessionLocal, get_db
from app.ingest import get_ingest_status, ingest_frames
from app.search import search_frames

router = APIRouter(tags=["frames"])


def _run_ingest_bg() -> None:
    db = SessionLocal()
    try:
        ingest_frames(db=db)
    finally:
        db.close()


@router.post("/ingest")
def trigger_ingest(
    background: bool = Query(False, description="Run ingestion as a background job"),
    background_tasks: BackgroundTasks = BackgroundTasks(),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Embed all frames in data/frames/, compute metadata, and store in ChromaDB + SQLite."""
    if background:
        background_tasks.add_task(_run_ingest_bg)
        return {"status": "started", "message": "Ingestion started in background. Poll /ingest/status."}
    return ingest_frames(db=db)


@router.get("/ingest/status")
def ingest_status() -> Dict[str, Any]:
    """Return current or last ingestion progress."""
    return get_ingest_status()


@router.get("/search")
def search(
    q: str = Query(..., min_length=1, description="Natural language search query"),
    n: int = Query(10, ge=1, le=100, description="Number of results"),
    time_of_day: Optional[str] = Query(None, description="Filter: day, dusk, or night"),
    sort_by: str = Query("similarity", description="Sort by: similarity or hard_case"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Text-to-frame semantic search with similarity scores and metadata filters."""
    results = search_frames(db=db, query=q, n=n, time_of_day=time_of_day, sort_by=sort_by)
    return {"query": q, "count": len(results), "results": results}


@router.get("/frames")
def list_frames(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """List ingested frames with metadata."""
    total = db.query(Frame).count()
    items: List[Frame] = (
        db.query(Frame).order_by(Frame.id.asc()).offset(offset).limit(limit).all()
    )
    return {
        "total": total,
        "frames": [
            {
                "frame_id": f.frame_id,
                "filename": f.filename,
                "image_url": f"/static/frames/{f.filename}",
                "brightness": f.brightness,
                "blur_score": f.blur_score,
                "time_of_day": f.time_of_day,
                "is_blurry": f.is_blurry,
                "speed_kmh": f.speed_kmh,
                "decel_ms2": f.decel_ms2,
            }
            for f in items
        ],
    }
