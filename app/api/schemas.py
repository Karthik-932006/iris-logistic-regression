"""Request and response models. Validation lives here, not in route functions."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class IrisFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sepal_length: float = Field(..., gt=0, le=15, examples=[5.1])
    sepal_width: float = Field(..., gt=0, le=15, examples=[3.5])
    petal_length: float = Field(..., gt=0, le=15, examples=[1.4])
    petal_width: float = Field(..., gt=0, le=15, examples=[0.2])

    def as_vector(self) -> list[float]:
        return [self.sepal_length, self.sepal_width, self.petal_length, self.petal_width]


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    samples: list[IrisFeatures] = Field(..., min_length=1, max_length=100)


class PredictionResponse(BaseModel):
    prediction: str
    probabilities: dict[str, float]
    confidence: float
    model_version: str


class BatchPredictionResponse(BaseModel):
    predictions: list[PredictionResponse]
    count: int


class HealthResponse(BaseModel):
    status: str
    service: str
    environment: str


class ReadyResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str | None = None


class ErrorBody(BaseModel):
    code: str
    message: str
    details: dict[str, Any] | None = None
    request_id: str | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody
