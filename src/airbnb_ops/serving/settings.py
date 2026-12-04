"""Serving settings from the environment. Credentials are never stored in code."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ..ml.settings import DEFAULT_EXPERIMENT_NAME, DEFAULT_TRACKING_URI

DEFAULT_THRESHOLD = 0.5
POSITIVE_LABEL = "high_demand_proxy"
NEGATIVE_LABEL = "not_high_demand_proxy"


def _clean(value: str | None) -> str | None:
    value = (value or "").strip()
    return value or None


@dataclass(frozen=True)
class ServingSettings:
    """Where the model comes from and what may override the run's own decision threshold.

    MODEL_URI      a path to an exported model (folder or export root) or a runs:/ / models:/ URI
    MLFLOW_RUN_ID  load runs:/<id>/model
    otherwise      the clean run tagged selected_for_serving in MLFLOW_EXPERIMENT_NAME, then the
                   exported model in `model_dir`
    """

    tracking_uri: str = DEFAULT_TRACKING_URI
    experiment_name: str = DEFAULT_EXPERIMENT_NAME
    run_id: str | None = None
    model_uri: str | None = None
    model_dir: Path = Path("models")
    threshold_override: float | None = None

    @classmethod
    def from_env(cls) -> ServingSettings:
        override = _clean(os.getenv("PREDICTION_THRESHOLD"))
        return cls(
            tracking_uri=os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI),
            experiment_name=os.getenv("MLFLOW_EXPERIMENT_NAME", DEFAULT_EXPERIMENT_NAME),
            run_id=_clean(os.getenv("MLFLOW_RUN_ID")),
            model_uri=_clean(os.getenv("MODEL_URI")),
            model_dir=Path(os.getenv("MODEL_DIR", "models")),
            threshold_override=float(override) if override else None,
        )
