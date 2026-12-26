"""Closed-loop pipeline endpoint: Mine -> Auto-Label & QA -> Stress-Test -> Automatic Weak-Spot Re-Mining."""

from __future__ import annotations

from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.agent import run_mining_agent
from app.autolabel import run_autolabel
from app.db import Dataset, get_db
from app.synthetic import run_synthetic_robustness_test

import json

router = APIRouter(tags=["pipeline"])


class FullLoopRequest(BaseModel):
    """Request body for running the end-to-end closed data-engine loop."""

    task: str = Field(
        default="Build a training set of night-time pedestrian and glare edge cases",
        min_length=3,
    )
    label_limit: int = Field(default=6, ge=1, le=50)
    synthetic_max_frames: int = Field(default=6, ge=1, le=25)


@router.post("/pipeline/run-full-loop")
def run_full_loop(
    payload: FullLoopRequest = FullLoopRequest(),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Execute the complete autonomous data curation loop:

    1. Mine edge cases with Gemini Agent (dedupe + export).
    2. Auto-label exported frames with Gemini VLM + kinematic telemetry QA.
    3. Stress-test the curated dataset with 5 synthetic degradations + YOLOv8n.
    4. Automatically feed any weak spot (<70% retention) back into a follow-up mining run.
    """
    try:
        # Step 1: Mine
        mine_res = run_mining_agent(db=db, task=payload.task)
        dataset_name = mine_res.get("dataset_name")
        if not dataset_name:
            raise HTTPException(
                status_code=500,
                detail="Mining agent did not export a dataset during full loop.",
            )

        ds = db.query(Dataset).filter(Dataset.name == dataset_name).first()
        frame_ids: List[str] = json.loads(ds.frame_ids_json) if ds else []

        # Step 2: Auto-label + Telemetry QA
        label_res = run_autolabel(
            db=db,
            frame_ids=frame_ids[: payload.label_limit],
            limit=payload.label_limit,
        )

        # Step 3: Synthetic Stress-Test
        synth_res = run_synthetic_robustness_test(
            db=db,
            dataset_name=dataset_name,
            max_frames=payload.synthetic_max_frames,
        )

        # Step 4: Automatic Closed-Loop Weak-Spot Re-Mining
        weak_spots = synth_res.get("weak_spots", [])
        feedback_res = None
        if weak_spots:
            ws_str = ", ".join(w.replace("_", " ") for w in weak_spots)
            followup_task = (
                f"Mine additional hard edge cases for weak perception conditions ({ws_str}), "
                f"remove duplicates, and export a robustness augmentation dataset."
            )
            feedback_res = run_mining_agent(db=db, task=followup_task)

        return {
            "status": "completed",
            "initial_dataset": dataset_name,
            "mine": mine_res,
            "autolabel": label_res,
            "synthetic": {
                "run_id": synth_res["run_id"],
                "frames_tested": synth_res["frames_tested"],
                "summary": synth_res["summary"],
                "weak_spots": weak_spots,
            },
            "automatic_feedback": feedback_res,
        }
    except HTTPException:
        raise
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Full loop failed: {exc}") from exc
