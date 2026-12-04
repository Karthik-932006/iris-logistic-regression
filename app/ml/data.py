"""Load the classic iris measurements. No network and no local CSV required."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.datasets import load_iris

from app.exceptions import TrainingError
from app.ml.constants import FEATURE_NAMES


@dataclass(frozen=True)
class Dataset:
    features: np.ndarray
    target: np.ndarray
    feature_names: tuple[str, ...]
    class_names: tuple[str, ...]


def load_dataset() -> Dataset:
    bunch = load_iris()
    features = np.asarray(bunch.data, dtype=float)
    target = np.asarray(bunch.target, dtype=int)
    class_names = tuple(str(name) for name in bunch.target_names)

    if features.ndim != 2 or features.shape[1] != len(FEATURE_NAMES):
        raise TrainingError(
            "Iris feature matrix has an unexpected shape.",
            details={"shape": list(features.shape)},
        )
    if len(class_names) < 2:
        raise TrainingError("Iris dataset did not expose at least two classes.")
    if not np.isfinite(features).all():
        raise TrainingError("Iris feature matrix contains non-finite values.")

    return Dataset(
        features=features,
        target=target,
        feature_names=FEATURE_NAMES,
        class_names=class_names,
    )
