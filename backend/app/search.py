"""Semantic text-to-frame search and near-duplicate detection over ChromaDB."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
from sqlalchemy.orm import Session

from app.db import Frame
from app.ingest import get_chroma_collection, get_clip_model


def search_frames(
    db: Session,
    query: str,
    n: int = 10,
    time_of_day: Optional[str] = None,
    sort_by: str = "similarity",
) -> List[Dict[str, Any]]:
    """Search ingested frames using CLIP text-to-image cosine similarity and optional metadata filters.

    When sort_by='hard_case', ranks candidates by a composite hard-case score combining
    CLIP similarity, kinematic hard_case_score (braking, close pedestrians, steering, night),
    and detector uncertainty (low VLM confidence when available).
    """
    collection = get_chroma_collection()
    total_count = collection.count()
    if total_count == 0:
        return []

    model = get_clip_model()
    query_embedding = model.encode(
        [query], convert_to_numpy=True, normalize_embeddings=True
    )[0].tolist()

    where_filter: Optional[Dict[str, Any]] = None
    if time_of_day and time_of_day.lower() in {"day", "dusk", "night"}:
        where_filter = {"time_of_day": time_of_day.lower()}

    n_results = min(max(1, n), total_count)
    res = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=where_filter,
        include=["distances", "metadatas"],
    )

    ids = res.get("ids", [[]])[0]
    distances = res.get("distances", [[]])[0]
    if not ids:
        return []

    frames_by_id = {
        f.frame_id: f for f in db.query(Frame).filter(Frame.frame_id.in_(ids)).all()
    }

    results: List[Dict[str, Any]] = []
    for fid, dist in zip(ids, distances):
        frame = frames_by_id.get(fid)
        if not frame:
            continue
        similarity = round(max(0.0, min(1.0, 1.0 - float(dist))), 4)
        combined_hard = round(0.55 * similarity + 0.45 * float(frame.hard_case_score or 0.0), 4)
        results.append(
            {
                "frame_id": frame.frame_id,
                "filename": frame.filename,
                "image_url": f"/static/frames/{frame.filename}",
                "score": similarity,
                "hard_case_score": combined_hard,
                "time_of_day": frame.time_of_day,
                "brightness": frame.brightness,
                "blur_score": frame.blur_score,
                "is_blurry": frame.is_blurry,
                "speed_kmh": frame.speed_kmh,
                "decel_ms2": frame.decel_ms2,
                "steering_deg": frame.steering_deg,
                "ped_min_dist_m": frame.ped_min_dist_m,
            }
        )

    if sort_by == "hard_case":
        results.sort(key=lambda r: r["hard_case_score"], reverse=True)

    return results


def detect_and_remove_duplicates(
    db: Session,
    frame_ids: List[str],
    similarity_threshold: float = 0.96,
) -> Dict[str, Any]:
    """Identify near-duplicate frames using CLIP embedding cosine similarity.

    When two frames exceed `similarity_threshold`, the sharper frame (higher blur_score)
    is kept and the redundant frame is removed.
    """
    unique_ids = list(dict.fromkeys(frame_ids))
    if len(unique_ids) <= 1:
        return {
            "kept": unique_ids,
            "removed": [],
            "removed_count": 0,
        }

    collection = get_chroma_collection()
    fetched = collection.get(ids=unique_ids, include=["embeddings"])
    fetched_ids: List[str] = fetched.get("ids", [])
    raw_embeddings = fetched.get("embeddings")

    if not fetched_ids or raw_embeddings is None or len(raw_embeddings) <= 1:
        return {
            "kept": unique_ids,
            "removed": [],
            "removed_count": 0,
        }

    emb_map: Dict[str, np.ndarray] = {}
    for fid, emb in zip(fetched_ids, raw_embeddings):
        vec = np.array(emb, dtype=np.float32)
        norm = np.linalg.norm(vec)
        emb_map[fid] = vec / norm if norm > 0 else vec

    frames_by_id = {
        f.frame_id: f
        for f in db.query(Frame).filter(Frame.frame_id.in_(unique_ids)).all()
    }

    # Sort candidates by sharpness (descending) so sharper frames win ties
    ordered = sorted(
        [fid for fid in unique_ids if fid in emb_map],
        key=lambda fid: frames_by_id[fid].blur_score if fid in frames_by_id else 0.0,
        reverse=True,
    )

    kept: List[str] = []
    removed: List[str] = []

    for fid in ordered:
        vec = emb_map[fid]
        is_dup = False
        for k_id in kept:
            sim = float(np.dot(vec, emb_map[k_id]))
            if sim >= similarity_threshold:
                is_dup = True
                break
        if is_dup:
            removed.append(fid)
        else:
            kept.append(fid)

    return {
        "kept": kept,
        "removed": removed,
        "removed_count": len(removed),
    }
