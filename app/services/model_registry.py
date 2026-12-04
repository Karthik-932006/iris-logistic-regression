"""Load the JSON artifact once and score requests from memory."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.exceptions import ArtifactError, ModelNotReadyError
from app.logging_config import get_logger
from app.ml.inference import predict_proba

logger = get_logger("registry")


class ScalerSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mean: list[float] = Field(min_length=1)
    scale: list[float] = Field(min_length=1)


class MetricsSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    accuracy: float
    precision_macro: float
    recall_macro: float
    f1_macro: float
    confusion_matrix: list[list[int]]
    n_train: int
    n_test: int


class ModelArtifact(BaseModel):
    model_config = ConfigDict(extra="allow")

    artifact_schema: str
    model_name: str
    model_version: str
    algorithm: str
    feature_names: list[str] = Field(min_length=1)
    class_names: list[str] = Field(min_length=2)
    hyperparameters: dict[str, Any]
    scaler: ScalerSpec
    coefficients: list[list[float]]
    intercept: list[float]
    metrics: MetricsSpec
    centroids: dict[str, list[float]]
    feature_ranges: list[dict[str, Any]]
    dataset: dict[str, Any]
    trained_at: str
    random_state: int
    test_size: float


@dataclass(frozen=True)
class Prediction:
    label: str
    probabilities: dict[str, float]
    confidence: float


class ModelRegistry:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.artifact: ModelArtifact | None = None

    @property
    def is_ready(self) -> bool:
        return self.artifact is not None

    def load(self) -> ModelArtifact:
        if not self.path.is_file():
            self.artifact = None
            raise ArtifactError(
                "Model artifact was not found. Train the model before serving predictions.",
                details={"path": str(self.path)},
            )
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            self.artifact = None
            raise ArtifactError(
                "Model artifact is not valid JSON.",
                details={"path": str(self.path), "reason": exc.msg},
            ) from exc
        except OSError as exc:
            self.artifact = None
            raise ArtifactError(
                "Model artifact could not be read.",
                details={"path": str(self.path), "reason": str(exc)},
            ) from exc

        try:
            parsed = ModelArtifact.model_validate(raw)
        except ValidationError as exc:
            self.artifact = None
            raise ArtifactError(
                "Model artifact failed schema validation.",
                details={"path": str(self.path), "errors": exc.error_count()},
            ) from exc

        n_features = len(parsed.feature_names)
        n_classes = len(parsed.class_names)
        if len(parsed.scaler.mean) != n_features or len(parsed.scaler.scale) != n_features:
            raise ArtifactError("Scaler length does not match feature names.")
        if len(parsed.intercept) != n_classes or len(parsed.coefficients) != n_classes:
            raise ArtifactError("Coefficient rows do not match class names.")
        if any(len(row) != n_features for row in parsed.coefficients):
            raise ArtifactError("A coefficient row does not match the feature count.")

        self.artifact = parsed
        logger.info(
            "model_loaded",
            extra={
                "path": str(self.path),
                "model_version": parsed.model_version,
                "accuracy": parsed.metrics.accuracy,
            },
        )
        return parsed

    def require(self) -> ModelArtifact:
        if self.artifact is None:
            raise ModelNotReadyError(
                "Model artifact is not loaded.",
                details={"path": str(self.path)},
            )
        return self.artifact

    def predict_many(self, rows: list[list[float]]) -> list[Prediction]:
        artifact = self.require()
        probabilities = predict_proba(np.asarray(rows, dtype=float), artifact.model_dump())
        predictions: list[Prediction] = []
        for row in probabilities:
            pairs = {
                name: float(row[index]) for index, name in enumerate(artifact.class_names)
            }
            label = max(pairs, key=pairs.__getitem__)
            predictions.append(
                Prediction(label=label, probabilities=pairs, confidence=pairs[label])
            )
        return predictions

    def predict_one(self, features: list[float]) -> Prediction:
        return self.predict_many([features])[0]

    def card(self) -> dict[str, Any]:
        artifact = self.require()
        return artifact.model_dump()
