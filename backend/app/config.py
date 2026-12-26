"""Configuration settings for the FSD Data Engine backend."""

from pathlib import Path
from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=[str(PROJECT_ROOT / ".env"), str(BACKEND_DIR / ".env")],
        env_file_encoding="utf-8",
        extra="ignore",
    )

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash-lite"
    clip_model: str = "clip-ViT-B-32"
    yolo_model: str = "yolov8n.pt"

    data_dir: Path = PROJECT_ROOT / "data"
    blur_threshold: float = 80.0
    duplicate_similarity_threshold: float = 0.96
    weak_spot_retention_threshold: float = 0.70
    video_max_upload_mb: int = 150
    video_max_duration_seconds: int = 120

    @property
    def frames_dir(self) -> Path:
        return self.data_dir / "frames"

    @property
    def telemetry_csv(self) -> Path:
        return self.data_dir / "telemetry.csv"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma_db"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "fsd_engine.db"

    @property
    def synthetic_dir(self) -> Path:
        return self.data_dir / "synthetic"

    @property
    def video_analysis_dir(self) -> Path:
        return self.data_dir / "video_analysis"

    @property
    def exports_dir(self) -> Path:
        return self.data_dir / "exports"

    def ensure_dirs(self) -> None:
        """Create required data subdirectories if they do not exist."""
        for path in (
            self.data_dir,
            self.frames_dir,
            self.chroma_dir,
            self.synthetic_dir,
            self.exports_dir,
            self.video_analysis_dir,
        ):
            path.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    """Return cached Settings instance."""
    settings = Settings()
    settings.ensure_dirs()
    return settings
