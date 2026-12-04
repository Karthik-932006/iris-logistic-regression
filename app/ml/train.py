"""Fit a scaled logistic regression and write a reviewable JSON artifact.

Coefficients are stored as JSON rather than pickle so the file can be diffed,
reviewed, and loaded without executing arbitrary code.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from app.exceptions import ArtifactError, TrainingError
from app.logging_config import get_logger
from app.ml.constants import (
    ARTIFACT_SCHEMA,
    DEFAULT_RANDOM_STATE,
    DEFAULT_TEST_SIZE,
    MODEL_VERSION,
)
from app.ml.data import Dataset, load_dataset
from app.ml.evaluate import classification_metrics
from app.ml.inference import predict_proba

logger = get_logger("train")

HYPERPARAMETERS: dict[str, Any] = {
    "penalty": "l2",
    "C": 1.0,
    "solver": "lbfgs",
    "max_iter": 500,
}


def build_estimator(random_state: int) -> Pipeline:
    classifier = LogisticRegression(
        C=float(HYPERPARAMETERS["C"]),
        solver=str(HYPERPARAMETERS["solver"]),
        max_iter=int(HYPERPARAMETERS["max_iter"]),
        random_state=random_state,
    )
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", classifier),
        ]
    )


def _class_means(dataset: Dataset) -> dict[str, list[float]]:
    means: dict[str, list[float]] = {}
    for index, name in enumerate(dataset.class_names):
        rows = dataset.features[dataset.target == index]
        means[name] = [float(value) for value in np.mean(rows, axis=0)]
    return means


def _feature_ranges(dataset: Dataset) -> list[dict[str, float | str]]:
    ranges: list[dict[str, float | str]] = []
    for index, name in enumerate(dataset.feature_names):
        column = dataset.features[:, index]
        low = float(np.min(column))
        high = float(np.max(column))
        ranges.append(
            {
                "name": name,
                "min": round(max(0.1, low - 0.2), 2),
                "max": round(high + 0.2, 2),
                "data_min": round(low, 2),
                "data_max": round(high, 2),
            }
        )
    return ranges


def fit_artifact(
    dataset: Dataset | None = None,
    *,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    data = dataset or load_dataset()
    logger.info(
        "training_started",
        extra={"samples": int(data.features.shape[0]), "test_size": test_size, "random_state": random_state},
    )

    try:
        x_train, x_test, y_train, y_test = train_test_split(
            data.features,
            data.target,
            test_size=test_size,
            random_state=random_state,
            stratify=data.target,
        )
    except ValueError as exc:
        raise TrainingError("Could not split the dataset.", details={"reason": str(exc)}) from exc

    estimator = build_estimator(random_state)
    try:
        estimator.fit(x_train, y_train)
    except Exception as exc:
        logger.exception("estimator_fit_failed")
        raise TrainingError("Logistic regression failed to fit.") from exc

    scaler = estimator.named_steps["scaler"]
    classifier = estimator.named_steps["clf"]
    class_names = [data.class_names[int(label)] for label in classifier.classes_]
    labels = [int(label) for label in classifier.classes_]

    y_pred = estimator.predict(x_test)
    metrics = classification_metrics(y_test, y_pred, labels=labels)
    metrics["n_train"] = int(x_train.shape[0])
    metrics["n_test"] = int(x_test.shape[0])

    # Guard the exported formula against the in-memory pipeline.
    exported_proba = predict_proba(
        x_test,
        {
            "feature_names": list(data.feature_names),
            "scaler": {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()},
            "coefficients": classifier.coef_.tolist(),
            "intercept": classifier.intercept_.tolist(),
        },
    )
    pipeline_proba = estimator.predict_proba(x_test)
    if not np.allclose(exported_proba, pipeline_proba, atol=1e-6):
        raise TrainingError("Exported coefficients do not match the fitted pipeline.")

    artifact: dict[str, Any] = {
        "artifact_schema": ARTIFACT_SCHEMA,
        "model_name": "iris-logistic-regression",
        "model_version": MODEL_VERSION,
        "algorithm": "logistic_regression",
        "framework": "scikit-learn",
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "random_state": random_state,
        "test_size": test_size,
        "feature_names": list(data.feature_names),
        "class_names": class_names,
        "hyperparameters": dict(HYPERPARAMETERS),
        "scaler": {
            "mean": [float(value) for value in scaler.mean_],
            "scale": [float(value) for value in scaler.scale_],
        },
        "coefficients": [[float(value) for value in row] for row in classifier.coef_],
        "intercept": [float(value) for value in classifier.intercept_],
        "metrics": metrics,
        "centroids": _class_means(data),
        "feature_ranges": _feature_ranges(data),
        "dataset": {
            "name": "iris",
            "source": "sklearn.datasets.load_iris",
            "n_samples": int(data.features.shape[0]),
            "citation": "Fisher, R. A. (1936). The use of multiple measurements in taxonomic problems.",
        },
    }

    logger.info(
        "training_finished",
        extra={
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
            "n_train": metrics["n_train"],
            "n_test": metrics["n_test"],
        },
    )
    return artifact


def save_artifact(artifact: dict[str, Any], path: Path) -> Path:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    except OSError as exc:
        raise ArtifactError(
            "Could not write the model artifact.",
            details={"path": str(path), "reason": str(exc)},
        ) from exc
    logger.info("artifact_written", extra={"path": str(path)})
    return path


def train_and_save(
    path: Path,
    *,
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> dict[str, Any]:
    artifact = fit_artifact(test_size=test_size, random_state=random_state)
    save_artifact(artifact, path)
    return artifact
