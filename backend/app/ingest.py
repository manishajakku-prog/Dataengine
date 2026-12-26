"""Frame ingestion: computes CLIP embeddings, image quality metadata, and stores in ChromaDB + SQLite."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sentence_transformers import SentenceTransformer
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import Frame

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

_clip_model: Optional[SentenceTransformer] = None
_chroma_client: Optional[chromadb.PersistentClient] = None
_model_lock = threading.Lock()

# Thread-safe progress tracker for POST /ingest
_ingest_status_lock = threading.Lock()
_ingest_status: Dict[str, Any] = {
    "status": "idle",
    "total": 0,
    "processed": 0,
    "skipped": 0,
    "message": "Not started",
}


def get_clip_model() -> SentenceTransformer:
    """Lazy-load and return the singleton CLIP sentence-transformer model."""
    global _clip_model
    if _clip_model is None:
        with _model_lock:
            if _clip_model is None:
                settings = get_settings()
                _clip_model = SentenceTransformer(settings.clip_model)
    return _clip_model


def get_chroma_collection():
    """Return the persistent ChromaDB collection configured with cosine distance."""
    global _chroma_client
    settings = get_settings()
    if _chroma_client is None:
        with _model_lock:
            if _chroma_client is None:
                _chroma_client = chromadb.PersistentClient(path=str(settings.chroma_dir))
    return _chroma_client.get_or_create_collection(
        name="fleet_frames",
        metadata={"hnsw:space": "cosine"},
    )


def get_ingest_status() -> Dict[str, Any]:
    """Return a snapshot of the current ingestion progress."""
    with _ingest_status_lock:
        return dict(_ingest_status)


def _update_ingest_status(**kwargs: Any) -> None:
    with _ingest_status_lock:
        _ingest_status.update(kwargs)


def compute_image_metadata(image_path: Path, blur_threshold: float = 80.0) -> Dict[str, Any]:
    """Compute brightness, Laplacian blur score, time_of_day, and is_blurry for an image."""
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    brightness = float(np.mean(gray))
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if brightness < 55.0:
        time_of_day = "night"
    elif brightness < 100.0:
        time_of_day = "dusk"
    else:
        time_of_day = "day"

    return {
        "brightness": round(brightness, 2),
        "blur_score": round(blur_score, 2),
        "time_of_day": time_of_day,
        "is_blurry": blur_score < blur_threshold,
    }


def _load_telemetry_map(telemetry_csv: Path) -> Dict[str, Dict[str, float]]:
    """Load telemetry.csv into a lookup dict keyed by frame_id."""
    if not telemetry_csv.exists():
        return {}
    df = pd.read_csv(telemetry_csv)
    telemetry: Dict[str, Dict[str, float]] = {}
    for _, row in df.iterrows():
        fid = str(row["frame_id"]).strip()
        telemetry[fid] = {
            "speed_kmh": float(row["speed_kmh"]) if pd.notna(row.get("speed_kmh")) else 0.0,
            "decel_ms2": float(row["decel_ms2"]) if pd.notna(row.get("decel_ms2")) else 0.0,
            "steering_deg": float(row["steering_deg"]) if "steering_deg" in row and pd.notna(row["steering_deg"]) else 0.0,
            "yaw_rate_dps": float(row["yaw_rate_dps"]) if "yaw_rate_dps" in row and pd.notna(row["yaw_rate_dps"]) else 0.0,
            "ped_min_dist_m": float(row["ped_min_dist_m"]) if "ped_min_dist_m" in row and pd.notna(row["ped_min_dist_m"]) else 50.0,
        }
    return telemetry


def _compute_kinematic_hard_score(telem: Dict[str, float], meta: Dict[str, Any]) -> float:
    """Compute a 0..1 hard-case score from braking, close pedestrians, steering, and low-light."""
    decel = float(telem.get("decel_ms2") or 0.0)
    ped_dist = float(telem.get("ped_min_dist_m") or 50.0)
    steering = abs(float(telem.get("steering_deg") or 0.0))
    brake_term = min(1.0, decel / 5.0) * 0.40
    ped_term = (1.0 if ped_dist < 12.0 else 0.0) * 0.30
    steer_term = min(1.0, steering / 30.0) * 0.15
    vis_term = 0.15 if (meta.get("time_of_day") == "night" or meta.get("is_blurry")) else 0.0
    return round(min(1.0, brake_term + ped_term + steer_term + vis_term), 4)


def ingest_frames(db: Session, batch_size: int = 16) -> Dict[str, Any]:
    """Embed all frames in data/frames/ with CLIP, compute metadata, and store in ChromaDB + SQLite."""
    settings = get_settings()
    settings.ensure_dirs()

    image_paths: List[Path] = sorted(
        p
        for p in settings.frames_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )
    total = len(image_paths)
    _update_ingest_status(
        status="running",
        total=total,
        processed=0,
        skipped=0,
        message=f"Ingesting {total} frames...",
    )

    if total == 0:
        _update_ingest_status(
            status="completed",
            total=0,
            processed=0,
            skipped=0,
            message="No images found in data/frames/",
        )
        return get_ingest_status()

    telemetry_map = _load_telemetry_map(settings.telemetry_csv)
    model = get_clip_model()
    collection = get_chroma_collection()

    processed = 0
    skipped = 0

    for start in range(0, total, batch_size):
        batch_paths = image_paths[start : start + batch_size]
        pil_images: List[Image.Image] = []
        valid_records: List[Dict[str, Any]] = []

        for img_path in batch_paths:
            try:
                meta = compute_image_metadata(img_path, settings.blur_threshold)
                pil_img = Image.open(img_path).convert("RGB")
                pil_images.append(pil_img)

                frame_id = img_path.stem
                telem = telemetry_map.get(frame_id, {})
                valid_records.append(
                    {
                        "frame_id": frame_id,
                        "filename": img_path.name,
                        "file_path": str(img_path),
                        "speed_kmh": telem.get("speed_kmh"),
                        "decel_ms2": telem.get("decel_ms2"),
                        "steering_deg": telem.get("steering_deg"),
                        "yaw_rate_dps": telem.get("yaw_rate_dps"),
                        "ped_min_dist_m": telem.get("ped_min_dist_m"),
                        "hard_case_score": _compute_kinematic_hard_score(telem, meta),
                        **meta,
                    }
                )
            except Exception:
                skipped += 1

        if not valid_records:
            continue

        embeddings = model.encode(
            pil_images, convert_to_numpy=True, normalize_embeddings=True
        )

        # Upsert into ChromaDB
        collection.upsert(
            ids=[r["frame_id"] for r in valid_records],
            embeddings=[emb.tolist() for emb in embeddings],
            metadatas=[
                {
                    "filename": r["filename"],
                    "time_of_day": r["time_of_day"],
                    "brightness": r["brightness"],
                    "blur_score": r["blur_score"],
                    "is_blurry": r["is_blurry"],
                }
                for r in valid_records
            ],
        )

        # Upsert into SQLite
        for r in valid_records:
            existing = db.query(Frame).filter(Frame.frame_id == r["frame_id"]).first()
            if existing:
                existing.filename = r["filename"]
                existing.file_path = r["file_path"]
                existing.brightness = r["brightness"]
                existing.blur_score = r["blur_score"]
                existing.time_of_day = r["time_of_day"]
                existing.is_blurry = r["is_blurry"]
                existing.speed_kmh = r["speed_kmh"]
                existing.decel_ms2 = r["decel_ms2"]
                existing.steering_deg = r["steering_deg"]
                existing.yaw_rate_dps = r["yaw_rate_dps"]
                existing.ped_min_dist_m = r["ped_min_dist_m"]
                existing.hard_case_score = r["hard_case_score"]
            else:
                db.add(Frame(**r))

        db.commit()
        processed += len(valid_records)
        _update_ingest_status(
            processed=processed,
            skipped=skipped,
            message=f"Processed {processed}/{total} frames",
        )

    _update_ingest_status(
        status="completed",
        total=total,
        processed=processed,
        skipped=skipped,
        message=f"Successfully ingested {processed} frames ({skipped} skipped).",
    )
    return get_ingest_status()
