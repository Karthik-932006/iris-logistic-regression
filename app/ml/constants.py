"""Names shared by training, the artifact, and the API."""

from __future__ import annotations

FEATURE_NAMES: tuple[str, ...] = (
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
)

ARTIFACT_SCHEMA = "1"
MODEL_VERSION = "1.0.0"
DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_STATE = 42
