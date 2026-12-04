"""API contract: success, validation, and a service that stays up without a model."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from tests.conftest import SETOSA


def test_health_ready_and_predict(client: TestClient) -> None:
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.headers["x-request-id"]

    ready = client.get("/ready")
    assert ready.status_code == 200
    assert ready.json()["model_loaded"] is True

    response = client.post("/v1/predict", json=SETOSA)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == "setosa"
    assert body["confidence"] > 0.5
    assert abs(sum(body["probabilities"].values()) - 1) < 1e-4

    card = client.get("/v1/model")
    assert card.status_code == 200
    assert card.json()["metrics"]["accuracy"] >= 0.9


def test_batch_predict(client: TestClient) -> None:
    response = client.post(
        "/v1/predict/batch",
        json={
            "samples": [
                SETOSA,
                {
                    "sepal_length": 6.5,
                    "sepal_width": 3.0,
                    "petal_length": 5.5,
                    "petal_width": 2.0,
                },
            ]
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["count"] == 2
    assert body["predictions"][0]["prediction"] == "setosa"
    assert body["predictions"][1]["prediction"] == "virginica"


def test_validation_error_envelope(client: TestClient) -> None:
    response = client.post(
        "/v1/predict",
        json={
            "sepal_length": -1,
            "sepal_width": 3.5,
            "petal_length": 1.4,
            "petal_width": 0.2,
        },
    )
    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert error["request_id"]


def test_unknown_field_rejected(client: TestClient) -> None:
    payload = dict(SETOSA)
    payload["species"] = "setosa"
    response = client.post("/v1/predict", json=payload)
    assert response.status_code == 422


def test_missing_model_stays_alive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("IRIS_MODEL_PATH", str(tmp_path / "missing.json"))
    monkeypatch.setenv("IRIS_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("IRIS_LOG_LEVEL", "ERROR")
    get_settings.cache_clear()
    from app.main import create_app

    with TestClient(create_app()) as client:
        assert client.get("/health").status_code == 200
        ready = client.get("/ready")
        assert ready.status_code == 503
        assert ready.json()["error"]["code"] == "model_not_ready"
        predicted = client.post("/v1/predict", json=SETOSA)
        assert predicted.status_code == 503
        assert predicted.json()["error"]["code"] == "model_not_ready"
    get_settings.cache_clear()
