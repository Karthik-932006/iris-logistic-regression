"""Artifact loading failures stay typed and do not crash the process."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.exceptions import ArtifactError
from app.services.model_registry import ModelRegistry


def test_missing_artifact(tmp_path: Path) -> None:
    registry = ModelRegistry(tmp_path / "missing.json")
    with pytest.raises(ArtifactError) as caught:
        registry.load()
    assert caught.value.code == "artifact_invalid"
    assert registry.is_ready is False


def test_corrupt_json(tmp_path: Path) -> None:
    path = tmp_path / "broken.json"
    path.write_text("{not-json", encoding="utf-8")
    registry = ModelRegistry(path)
    with pytest.raises(ArtifactError):
        registry.load()


def test_schema_rejected(tmp_path: Path) -> None:
    path = tmp_path / "partial.json"
    path.write_text('{"artifact_schema": "1"}', encoding="utf-8")
    registry = ModelRegistry(path)
    with pytest.raises(ArtifactError):
        registry.load()
