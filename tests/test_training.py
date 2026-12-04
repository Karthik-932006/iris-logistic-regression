"""Training writes a usable artifact and beats a sane accuracy floor."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from app.ml.inference import predict_proba
from app.ml.train import train_and_save


def test_train_writes_artifact_and_holds_accuracy(tmp_path: Path) -> None:
    path = tmp_path / "iris_logreg.json"
    artifact = train_and_save(path)

    assert path.is_file()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["artifact_schema"] == "1"
    assert saved["class_names"] == ["setosa", "versicolor", "virginica"]
    assert artifact["metrics"]["accuracy"] >= 0.9
    assert artifact["metrics"]["f1_macro"] >= 0.9
    assert len(artifact["coefficients"]) == 3
    assert len(artifact["coefficients"][0]) == 4


def test_probabilities_sum_to_one(tmp_path: Path) -> None:
    artifact = train_and_save(tmp_path / "model.json")
    sample = np.asarray([[5.1, 3.5, 1.4, 0.2]], dtype=float)
    probabilities = predict_proba(sample, artifact)
    assert probabilities.shape == (1, 3)
    assert np.isclose(probabilities.sum(), 1.0)
    assert int(np.argmax(probabilities)) == 0
