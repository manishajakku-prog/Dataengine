"""FastAPI application entrypoint for the FSD Data Engine."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.db import init_db
from app.routers import agent, datasets, frames, labels, metrics, pipeline, review, synthetic, video_analysis


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize directories and SQLite database on startup."""
    settings = get_settings()
    settings.ensure_dirs()
    init_db()
    yield


app = FastAPI(
    title="FSD Data Engine API",
    description="Agentic system for autonomous driving fleet data curation, QA, and synthetic stress-testing.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

settings = get_settings()
settings.ensure_dirs()

app.mount(
    "/static/frames",
    StaticFiles(directory=str(settings.frames_dir)),
    name="static-frames",
)
app.mount(
    "/static/synthetic",
    StaticFiles(directory=str(settings.synthetic_dir)),
    name="static-synthetic",
)
app.mount(
    "/static/video-analysis",
    StaticFiles(directory=str(settings.video_analysis_dir)),
    name="static-video-analysis",
)

app.include_router(frames.router)
app.include_router(agent.router)
app.include_router(labels.router)
app.include_router(review.router)
app.include_router(synthetic.router)
app.include_router(datasets.router)
app.include_router(metrics.router)
app.include_router(pipeline.router)
app.include_router(video_analysis.router)


@app.get("/")
def root() -> dict[str, str]:
    """Root endpoint with API info and docs link."""
    return {
        "service": "FSD Data Engine API",
        "status": "running",
        "docs": "/docs",
        "health": "/health",
        "frontend": "http://127.0.0.1:5173",
    }


@app.get("/health")
def health_check() -> dict[str, str]:
    """Simple health check endpoint."""
    return {"status": "ok"}
