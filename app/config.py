"""Runtime configuration. Every field can be overridden with an IRIS_ environment variable."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="IRIS_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "iris-logistic-api"
    env: str = "development"
    log_level: str = "INFO"
    log_json: bool = False
    log_dir: Path = Path("logs")
    model_path: Path = Path("models/iris_logreg.json")
    cors_origins: str = "http://localhost:3000,http://localhost:8080"
    host: str = "0.0.0.0"
    port: int = Field(default=8000, ge=1, le=65535)

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
