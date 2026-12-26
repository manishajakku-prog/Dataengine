"""Routes for running the Gemini edge-case mining agent."""

from __future__ import annotations

from typing import Any, Dict

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.agent import run_mining_agent
from app.db import get_db

router = APIRouter(tags=["agent"])


class AgentRunRequest(BaseModel):
    """Request body for running the edge-case mining agent."""

    task: str = Field(..., min_length=3, description="Natural-language curation task")


@router.post("/agent/run")
def run_agent(
    payload: AgentRunRequest, db: Session = Depends(get_db)
) -> Dict[str, Any]:
    """Execute the Gemini tool-calling mining agent and return summary + tool trace."""
    try:
        return run_mining_agent(db=db, task=payload.task)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc
