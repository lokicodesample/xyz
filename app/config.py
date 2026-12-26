"""Centralized configuration for GeoVision AI loaded from environment / .env."""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Runtime settings with sensible classroom defaults."""

    app_name: str = "GeoVision AI - Satellite Land-Use API"
    app_version: str = "1.0.0"
    debug: bool = False

    # SQLite default for zero-config demos; switch to PostgreSQL/MySQL via .env
    database_url: str = f"sqlite:///{(BASE_DIR / 'geovision.db').as_posix()}"

    model_path: str = "artifacts/geovision_resnet18.pt"
    metadata_path: str = "artifacts/model_metadata.json"

    confidence_review_threshold: float = 0.70
    max_upload_mb: int = 10
    max_batch_size: int = 16
    cors_origins: str = "*"

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def resolved_model_path(self) -> Path:
        path = Path(self.model_path)
        return path if path.is_absolute() else BASE_DIR / path

    @property
    def resolved_metadata_path(self) -> Path:
        path = Path(self.metadata_path)
        return path if path.is_absolute() else BASE_DIR / path

    @property
    def cors_origin_list(self):
        if self.cors_origins.strip() == "*":
            return ["*"]
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
