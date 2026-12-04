"""Score samples from the JSON artifact. Same math as scikit-learn's pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.exceptions import PredictionError


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    totals = np.sum(exp, axis=-1, keepdims=True)
    return exp / totals


def predict_proba(features: np.ndarray, artifact: dict[str, Any]) -> np.ndarray:
    """Return class probabilities. `features` is shape (n_samples, n_features)."""
    matrix = np.asarray(features, dtype=float)
    expected = len(artifact["feature_names"])
    if matrix.ndim != 2 or matrix.shape[1] != expected:
        raise PredictionError(
            "Feature matrix shape does not match the trained model.",
            details={"expected_features": expected, "received_shape": list(matrix.shape)},
        )
    if not np.isfinite(matrix).all():
        raise PredictionError("Features must be finite numbers.")

    mean = np.asarray(artifact["scaler"]["mean"], dtype=float)
    scale = np.asarray(artifact["scaler"]["scale"], dtype=float)
    if np.any(scale == 0):
        raise PredictionError("Model scaler contains a zero scale and cannot be applied.")

    scaled = (matrix - mean) / scale
    coefficients = np.asarray(artifact["coefficients"], dtype=float)
    intercept = np.asarray(artifact["intercept"], dtype=float)
    logits = scaled @ coefficients.T + intercept
    return softmax(logits)
