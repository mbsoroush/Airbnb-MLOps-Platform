"""Loading the model without ever crashing the API, and describing what was loaded."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .bundle import ModelBundle, load_export
from .contract import FEATURE_COLUMNS
from .settings import DEFAULT_THRESHOLD, ServingSettings

Attempt = tuple[str, Callable[[], ModelBundle]]


@dataclass
class ServiceState:
    bundle: ModelBundle | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)
    threshold: float = DEFAULT_THRESHOLD
    threshold_source: str = "default"

    @property
    def loaded(self) -> bool:
        return self.bundle is not None


def build_attempts(settings: ServingSettings) -> list[Attempt]:
    """The ordered ways to obtain a model for these settings (nothing is loaded here)."""
    from .mlflow_source import load_mlflow_bundle

    uri = settings.model_uri
    if uri:
        if uri.startswith(("runs:/", "models:/")):
            return [(f"MLflow {uri}", lambda: load_mlflow_bundle(settings, model_uri=uri))]
        return [(f"export {uri}", lambda: load_export(Path(uri)))]
    attempts: list[Attempt] = []
    if settings.run_id:
        attempts.append((f"MLflow run {settings.run_id}",
                         lambda: load_mlflow_bundle(settings, run_id=settings.run_id)))
    else:
        attempts.append((f"MLflow run tagged selected_for_serving in {settings.experiment_name}",
                         lambda: load_mlflow_bundle(settings)))
    attempts.append((f"export {settings.model_dir}", lambda: load_export(settings.model_dir)))
    return attempts


def resolve_threshold(bundle: ModelBundle, settings: ServingSettings) -> tuple[float, str]:
    """Environment override, then the selected run's own threshold, then 0.5."""
    if settings.threshold_override is not None:
        return settings.threshold_override, "PREDICTION_THRESHOLD environment variable"
    raw = bundle.params.get("threshold")
    try:
        return float(raw), "selected run parameter"
    except (TypeError, ValueError):
        return DEFAULT_THRESHOLD, "default"


def version_report(bundle: ModelBundle) -> dict[str, Any]:
    """scikit-learn version the model was trained with against the one serving it."""
    try:
        import sklearn

        serving = sklearn.__version__
    except ImportError:  # pragma: no cover - serving always has scikit-learn
        serving = None
    trained = bundle.tags.get("sklearn_version")
    return {
        "trained_sklearn": trained,
        "serving_sklearn": serving,
        "match": None if trained is None or serving is None else trained == serving,
    }


class ModelService:
    """Holds the loaded model. `load()` never raises: a failure is stored and reported."""

    def __init__(
        self, settings: ServingSettings | None = None, attempts: Sequence[Attempt] | None = None
    ) -> None:
        self.settings = settings or ServingSettings()
        self._attempts = list(attempts) if attempts is not None else None
        self.state = ServiceState()

    def load(self) -> None:
        self.state = ServiceState()
        attempts = (
            self._attempts if self._attempts is not None else build_attempts(self.settings)
        )
        failures: list[str] = []
        for name, attempt in attempts:
            try:
                bundle = attempt()
            except Exception as exc:  # noqa: BLE001 - any failure must be reported, not raised
                failures.append(f"{name}: {type(exc).__name__}: {exc}")
                continue
            self.state.bundle = bundle
            self.state.threshold, self.state.threshold_source = resolve_threshold(
                bundle, self.settings
            )
            versions = version_report(bundle)
            if versions["match"] is False:
                self.state.warnings.append(
                    f"scikit-learn {versions['serving_sklearn']} is serving a model trained with "
                    f"{versions['trained_sklearn']}; predictions may differ or fail."
                )
            return
        self.state.error = "No model could be loaded. " + " | ".join(failures)

    @property
    def columns(self) -> list[str]:
        if self.state.bundle and self.state.bundle.input_columns:
            return list(self.state.bundle.input_columns)
        return list(FEATURE_COLUMNS)

    def require_model(self) -> ModelBundle:
        if self.state.bundle is None:
            raise RuntimeError(self.state.error or "Model is not loaded.")
        return self.state.bundle

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.state.loaded else "error",
            "model_loaded": self.state.loaded,
            "error": self.state.error,
            "warnings": list(self.state.warnings),
        }

    def info(self) -> dict[str, Any]:
        bundle = self.state.bundle
        tags = bundle.tags if bundle else {}
        return {
            "model_loaded": self.state.loaded,
            "source": bundle.source if bundle else None,
            "model_uri": bundle.model_uri if bundle else None,
            "tracking_uri": self.settings.tracking_uri,
            "experiment_name": self.settings.experiment_name,
            "run_id": bundle.run_id if bundle else None,
            "run_name": bundle.run_name if bundle else None,
            "dataset_version": tags.get("dataset_version"),
            "dataset_sha256": tags.get("dataset_sha256"),
            "cutoff_date": tags.get("cutoff_date"),
            "target": "high_demand_proxy",
            "threshold": self.state.threshold,
            "threshold_source": self.state.threshold_source,
            "metrics": bundle.metrics if bundle else {},
            "params": bundle.params if bundle else {},
            "tags": tags,
            "feature_count": len(self.columns),
            "excluded_constant_columns": bundle.excluded_constant_columns if bundle else [],
            "versions": version_report(bundle) if bundle else {},
            "warnings": list(self.state.warnings),
            "error": self.state.error,
        }
