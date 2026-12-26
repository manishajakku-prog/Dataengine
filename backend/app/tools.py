"""Agent tools for mining, deduplicating, and exporting curated training datasets."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import Dataset, Frame, Label
from app.search import detect_and_remove_duplicates, search_frames as _search_frames


def tool_search_frames(
    db: Session,
    query: str,
    n: int = 10,
    time_of_day: Optional[str] = None,
) -> Dict[str, Any]:
    """Search fleet frames by natural-language description and optional time_of_day filter."""
    results = _search_frames(db=db, query=query, n=n, time_of_day=time_of_day)
    return {
        "query": query,
        "time_of_day": time_of_day,
        "count": len(results),
        "frame_ids": [r["frame_id"] for r in results],
        "frames": [
            {
                "frame_id": r["frame_id"],
                "score": r["score"],
                "time_of_day": r["time_of_day"],
                "is_blurry": r["is_blurry"],
            }
            for r in results
        ],
    }


def tool_mine_edge_cases(
    db: Session,
    scenarios: List[str],
    n_per_scenario: int = 8,
    time_of_day: Optional[str] = None,
) -> Dict[str, Any]:
    """Mine fleet frames across multiple rare failure scenarios and merge candidate frame IDs."""
    all_ids: List[str] = []
    per_scenario: Dict[str, List[Dict[str, Any]]] = {}

    for scenario in scenarios:
        hits = _search_frames(
            db=db, query=scenario, n=n_per_scenario, time_of_day=time_of_day
        )
        per_scenario[scenario] = [
            {"frame_id": h["frame_id"], "score": h["score"]} for h in hits
        ]
        for h in hits:
            if h["frame_id"] not in all_ids:
                all_ids.append(h["frame_id"])

    return {
        "scenarios": scenarios,
        "total_unique_candidates": len(all_ids),
        "frame_ids": all_ids,
        "per_scenario": per_scenario,
    }


def tool_remove_duplicates(
    db: Session,
    frame_ids: List[str],
    similarity_threshold: float = 0.96,
) -> Dict[str, Any]:
    """Remove near-duplicate frames from a candidate list, keeping sharper frames."""
    return detect_and_remove_duplicates(
        db=db, frame_ids=frame_ids, similarity_threshold=similarity_threshold
    )


def _sanitize_dataset_name(name: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_")
    return cleaned or "curated_dataset"


def tool_export_dataset(
    db: Session,
    name: str,
    frame_ids: List[str],
    description: str = "",
    duplicates_removed: int = 0,
) -> Dict[str, Any]:
    """Export a curated, deduplicated list of frames as a versioned JSON dataset."""
    settings = get_settings()
    settings.ensure_dirs()

    base_name = _sanitize_dataset_name(name)
    # Strip trailing _vN if present to compute next version cleanly
    base_stem = re.sub(r"_v\d+$", "", base_name)
    existing_versions = (
        db.query(Dataset)
        .filter(Dataset.name.like(f"{base_stem}%"))
        .order_by(Dataset.version.desc())
        .all()
    )
    next_version = (existing_versions[0].version + 1) if existing_versions else 1
    versioned_name = f"{base_stem}_v{next_version}"

    unique_ids = list(dict.fromkeys(frame_ids))
    frames = db.query(Frame).filter(Frame.frame_id.in_(unique_ids)).all()
    frames_map = {f.frame_id: f for f in frames}
    labels = db.query(Label).filter(Label.frame_id.in_(unique_ids)).all()
    labels_map = {lb.frame_id: lb for lb in labels}

    records: List[Dict[str, Any]] = []
    for fid in unique_ids:
        f = frames_map.get(fid)
        if not f:
            continue
        lb = labels_map.get(fid)
        records.append(
            {
                "frame_id": f.frame_id,
                "filename": f.filename,
                "time_of_day": f.time_of_day,
                "brightness": f.brightness,
                "blur_score": f.blur_score,
                "is_blurry": f.is_blurry,
                "telemetry": {
                    "speed_kmh": f.speed_kmh,
                    "decel_ms2": f.decel_ms2,
                },
                "label": (
                    {
                        "objects": json.loads(lb.objects_json),
                        "weather": lb.weather,
                        "ego_state": lb.ego_state,
                        "hazard": lb.hazard,
                        "confidence": lb.confidence,
                        "is_approved": lb.is_approved,
                    }
                    if lb
                    else None
                ),
            }
        )

    export_path = settings.exports_dir / f"{versioned_name}.json"
    payload = {
        "name": versioned_name,
        "version": next_version,
        "description": description,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "frame_count": len(records),
        "duplicates_removed": duplicates_removed,
        "frames": records,
    }
    export_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    dataset = Dataset(
        name=versioned_name,
        version=next_version,
        description=description,
        frame_ids_json=json.dumps([r["frame_id"] for r in records]),
        frame_count=len(records),
        duplicates_removed=duplicates_removed,
        export_path=str(export_path),
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)

    return {
        "dataset_name": dataset.name,
        "version": dataset.version,
        "frame_count": dataset.frame_count,
        "duplicates_removed": dataset.duplicates_removed,
        "export_path": dataset.export_path,
    }
