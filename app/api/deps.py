"""FastAPI dependencies."""

from __future__ import annotations

from fastapi import Request

from app.exceptions import ModelNotReadyError
from app.services.model_registry import ModelRegistry


def get_registry(request: Request) -> ModelRegistry:
    registry = getattr(request.app.state, "registry", None)
    if not isinstance(registry, ModelRegistry):
        raise ModelNotReadyError("Model registry is not initialized.")
    return registry
