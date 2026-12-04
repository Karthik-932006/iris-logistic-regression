"""Expected failures and the JSON shape returned to API clients."""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Failure that maps to a controlled HTTP response. Do not leak internals."""

    status_code = 500
    code = "internal_error"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if code is not None:
            self.code = code
        self.details = details or {}

    def to_payload(self, request_id: str | None) -> dict[str, Any]:
        error: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.details:
            error["details"] = self.details
        if request_id and request_id != "-":
            error["request_id"] = request_id
        return {"error": error}


class ModelNotReadyError(AppError):
    status_code = 503
    code = "model_not_ready"


class PredictionError(AppError):
    status_code = 422
    code = "prediction_failed"


class TrainingError(AppError):
    status_code = 500
    code = "training_failed"


class ArtifactError(AppError):
    status_code = 500
    code = "artifact_invalid"
