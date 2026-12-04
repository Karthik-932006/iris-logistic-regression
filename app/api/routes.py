"""HTTP routes for health, model inspection, and classification."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_registry
from app.api.schemas import (
    BatchPredictionResponse,
    BatchPredictRequest,
    HealthResponse,
    IrisFeatures,
    PredictionResponse,
    ReadyResponse,
)
from app.config import Settings, get_settings
from app.exceptions import ModelNotReadyError, PredictionError
from app.logging_config import get_logger
from app.services.model_registry import ModelRegistry

logger = get_logger("api")

router = APIRouter()


def _to_response(registry: ModelRegistry, features: list[float]) -> PredictionResponse:
    artifact = registry.require()
    try:
        prediction = registry.predict_one(features)
    except PredictionError:
        raise
    except Exception as exc:
        logger.exception("predict_failed")
        raise PredictionError("The model could not score this sample.") from exc

    logger.info(
        "prediction",
        extra={"predicted_class": prediction.label, "confidence": round(prediction.confidence, 6)},
    )
    return PredictionResponse(
        prediction=prediction.label,
        probabilities={key: round(value, 6) for key, value in prediction.probabilities.items()},
        confidence=round(prediction.confidence, 6),
        model_version=artifact.model_version,
    )


@router.get("/health", response_model=HealthResponse, tags=["operations"])
def health(settings: Settings = Depends(get_settings)) -> HealthResponse:
    return HealthResponse(status="ok", service=settings.app_name, environment=settings.env)


@router.get("/ready", response_model=ReadyResponse, tags=["operations"])
def ready(registry: ModelRegistry = Depends(get_registry)) -> ReadyResponse:
    if not registry.is_ready or registry.artifact is None:
        raise ModelNotReadyError(
            "Model artifact is not loaded.",
            details={"path": str(registry.path)},
        )
    return ReadyResponse(
        status="ready",
        model_loaded=True,
        model_version=registry.artifact.model_version,
    )


@router.get("/v1/model", tags=["model"])
def model_card(registry: ModelRegistry = Depends(get_registry)) -> dict:
    return registry.card()


@router.post("/v1/predict", response_model=PredictionResponse, tags=["predict"])
def predict(
    payload: IrisFeatures,
    registry: ModelRegistry = Depends(get_registry),
) -> PredictionResponse:
    return _to_response(registry, payload.as_vector())


@router.post("/v1/predict/batch", response_model=BatchPredictionResponse, tags=["predict"])
def predict_batch(
    payload: BatchPredictRequest,
    registry: ModelRegistry = Depends(get_registry),
) -> BatchPredictionResponse:
    artifact = registry.require()
    try:
        predictions = registry.predict_many([sample.as_vector() for sample in payload.samples])
    except PredictionError:
        raise
    except Exception as exc:
        logger.exception("batch_predict_failed")
        raise PredictionError("The model could not score this batch.") from exc

    logger.info("batch_prediction", extra={"count": len(predictions)})
    responses = [
        PredictionResponse(
            prediction=item.label,
            probabilities={key: round(value, 6) for key, value in item.probabilities.items()},
            confidence=round(item.confidence, 6),
            model_version=artifact.model_version,
        )
        for item in predictions
    ]
    return BatchPredictionResponse(predictions=responses, count=len(responses))
