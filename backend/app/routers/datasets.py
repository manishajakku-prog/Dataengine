"""Routes for listing, creating, and downloading curated datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.db import Dataset, get_db
from app.tools import tool_export_dataset, tool_remove_duplicates

router = APIRouter(tags=["datasets"])


class ManualDatasetRequest(BaseModel):
    """Request body for manually creating/exporting a dataset from Search results."""

    name: str = Field(..., min_length=1)
    frame_ids: List[str] = Field(..., min_length=1)
    description: str = "Curated manually from semantic search"
    dedupe: bool = True


@router.get("/datasets")
def list_datasets(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """List all curated, versioned datasets."""
    items = db.query(Dataset).order_by(Dataset.created_at.desc()).all()
    return {
        "count": len(items),
        "datasets": [
            {
                "id": d.id,
                "name": d.name,
                "version": d.version,
                "description": d.description,
                "frame_count": d.frame_count,
                "duplicates_removed": d.duplicates_removed,
                "created_at": d.created_at.isoformat(),
                "download_url": f"/datasets/{d.name}/download",
            }
            for d in items
        ],
    }


@router.post("/datasets")
def create_dataset(
    payload: ManualDatasetRequest, db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """Create and export a versioned dataset from selected frame_ids."""
    frame_ids = payload.frame_ids
    removed_count = 0
    if payload.dedupe:
        deduped = tool_remove_duplicates(db=db, frame_ids=frame_ids)
        frame_ids = deduped["kept"]
        removed_count = deduped["removed_count"]

    return tool_export_dataset(
        db=db,
        name=payload.name,
        frame_ids=frame_ids,
        description=payload.description,
        duplicates_removed=removed_count,
    )


@router.get("/datasets/{name}/download")
def download_dataset(name: str, db: Session = Depends(get_db)) -> FileResponse:
    """Download a curated dataset as a JSON file."""
    dataset = db.query(Dataset).filter(Dataset.name == name).first()
    if not dataset:
        raise HTTPException(status_code=404, detail=f"Dataset '{name}' not found.")

    export_path = Path(dataset.export_path)
    if not export_path.exists():
        # Rebuild if missing on disk
        export_path.parent.mkdir(parents=True, exist_ok=True)
        export_path.write_text(
            json.dumps(
                {
                    "name": dataset.name,
                    "version": dataset.version,
                    "frame_ids": json.loads(dataset.frame_ids_json),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return FileResponse(
        path=str(export_path),
        media_type="application/json",
        filename=f"{dataset.name}.json",
    )
