"""Shared fixtures. Each test gets its own artifact and log directory."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.ml.train import train_and_save

SETOSA = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}


@pytest.fixture()
def model_path(tmp_path: Path) -> Path:
    destination = tmp_path / "models" / "iris_logreg.json"
    train_and_save(destination)
    return destination


@pytest.fixture()
def client(model_path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("IRIS_MODEL_PATH", str(model_path))
    monkeypatch.setenv("IRIS_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("IRIS_LOG_LEVEL", "WARNING")
    monkeypatch.setenv("IRIS_ENV", "test")
    get_settings.cache_clear()
    from app.main import create_app

    application = create_app()
    with TestClient(application) as test_client:
        yield test_client
    get_settings.cache_clear()
