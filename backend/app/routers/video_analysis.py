"""Local upload, processing, and export routes for offline video analysis."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse

from app.config import get_settings
from app.video_analysis import (
    SUPPORTED_VIDEO_SUFFIXES,
    analyze_video,
    create_analysis_id,
    upgrade_saved_analysis,
)

router = APIRouter(tags=["offline video analysis"])


@router.post("/video-analysis", status_code=201)
async def upload_video(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Store an uploaded video locally, analyze it, and save its JSON result."""
    settings = get_settings()
    original_filename = Path(file.filename or "video").name
    suffix = Path(original_filename).suffix.lower()
    if suffix not in SUPPORTED_VIDEO_SUFFIXES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported video format. Supported extensions: {', '.join(sorted(SUPPORTED_VIDEO_SUFFIXES))}.",
        )

    analysis_id = create_analysis_id()
    analysis_folder = settings.video_analysis_dir / analysis_id
    analysis_folder.mkdir(parents=True, exist_ok=False)
    video_path = analysis_folder / f"input{suffix}"
    max_bytes = settings.video_max_upload_mb * 1024 * 1024
    total_bytes = 0

    try:
        with video_path.open("wb") as output:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Video exceeds the {settings.video_max_upload_mb} MB upload limit.",
                    )
                output.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded video is empty.")

        return await run_in_threadpool(analyze_video, video_path, analysis_id, original_filename)
    except HTTPException:
        shutil.rmtree(analysis_folder, ignore_errors=True)
        raise
    except ValueError as exc:
        shutil.rmtree(analysis_folder, ignore_errors=True)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        shutil.rmtree(analysis_folder, ignore_errors=True)
        raise HTTPException(status_code=500, detail=f"Video analysis failed: {exc}") from exc
    finally:
        await file.close()


@router.get("/video-analysis")
def list_video_analyses() -> Dict[str, Any]:
    """List saved analyses without returning their per-frame payloads."""
    settings = get_settings()
    analyses = []
    for folder in settings.video_analysis_dir.iterdir():
        result_path = folder / "analysis.json"
        if not folder.is_dir() or not result_path.is_file():
            continue
        try:
            result = json.loads(result_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        analyses.append(
            {
                "analysis_id": result["analysis_id"],
                "filename": result["filename"],
                "created_at": result["created_at"],
                "duration_seconds": result["duration_seconds"],
                "frame_count": result["frame_count"],
                "warning_count": len(result["warning_events"]),
            }
        )
    analyses.sort(key=lambda item: item["created_at"], reverse=True)
    return {"analyses": analyses}


def _analysis_file(analysis_id: str, filename: str) -> Path:
    if len(analysis_id) != 32 or any(char not in "0123456789abcdef" for char in analysis_id):
        raise HTTPException(status_code=404, detail="Video analysis not found.")
    path = get_settings().video_analysis_dir / analysis_id / filename
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Video analysis not found.")
    return path


@router.get("/video-analysis/{analysis_id}")
def get_video_analysis(analysis_id: str) -> Dict[str, Any]:
    """Return one saved analysis."""
    path = _analysis_file(analysis_id, "analysis.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    if upgrade_saved_analysis(result):
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


@router.get("/video-analysis/{analysis_id}/export")
def export_video_analysis(analysis_id: str) -> FileResponse:
    """Download the full analysis as JSON."""
    path = _analysis_file(analysis_id, "analysis.json")
    result = json.loads(path.read_text(encoding="utf-8"))
    if upgrade_saved_analysis(result):
        path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return FileResponse(
        path=str(path),
        media_type="application/json",
        filename=f"video-analysis-{analysis_id}.json",
    )
