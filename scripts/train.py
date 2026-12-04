"""Train the iris logistic regression model and write models/iris_logreg.json."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.exceptions import AppError
from app.logging_config import configure_logging, get_logger
from app.ml.train import train_and_save

logger = get_logger("cli")


def main() -> int:
    settings = get_settings()
    configure_logging(settings)
    try:
        artifact = train_and_save(settings.model_path)
    except AppError as exc:
        logger.error("train_failed", extra={"code": exc.code, "reason": exc.message})
        return 1
    except Exception:
        logger.exception("train_unhandled")
        return 1

    metrics = artifact["metrics"]
    logger.info(
        "train_complete",
        extra={
            "path": str(settings.model_path),
            "accuracy": metrics["accuracy"],
            "f1_macro": metrics["f1_macro"],
        },
    )
    print(
        f"Wrote {settings.model_path}  "
        f"accuracy={metrics['accuracy']:.4f}  f1_macro={metrics['f1_macro']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
