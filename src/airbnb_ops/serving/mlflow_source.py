"""Loading a model and its run metadata from MLflow. The only serving module that uses MLflow,
and only inside functions, so the API image does not need it when it serves an export."""
from __future__ import annotations

import os

from .bundle import ModelBundle
from .settings import ServingSettings

SELECTION_FILTER = "tags.selected_for_serving = 'true' and tags.leakage_status = 'clean'"


def _run_details(client, run_id: str) -> dict:
    run = client.get_run(run_id)
    tags = {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")}
    return {
        "run_name": run.data.tags.get("mlflow.runName"),
        "tags": tags,
        "params": dict(run.data.params),
        "metrics": dict(run.data.metrics),
    }


def _feature_columns(run_id: str) -> dict:
    import mlflow

    try:
        return mlflow.artifacts.load_dict(f"runs:/{run_id}/feature_columns.json")
    except Exception:  # noqa: BLE001 - the artifact is optional; the contract is the fallback
        return {}


def _select_run_id(client, settings: ServingSettings) -> str:
    experiment = client.get_experiment_by_name(settings.experiment_name)
    if experiment is None:
        raise ValueError(f"experiment {settings.experiment_name!r} not found")
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=SELECTION_FILTER,
        order_by=["attributes.start_time DESC"],
        max_results=5,
    )
    if not runs:
        raise ValueError(
            f"no clean run tagged selected_for_serving in experiment {settings.experiment_name!r}"
        )
    return runs[0].info.run_id


def load_mlflow_bundle(
    settings: ServingSettings, *, run_id: str | None = None, model_uri: str | None = None
) -> ModelBundle:
    """Load by explicit run id, by a runs:/ or models:/ URI, or the run tagged for serving."""
    # A dead server must fail fast instead of delaying the API start for minutes.
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
    import mlflow
    import mlflow.sklearn
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(settings.tracking_uri)
    client = MlflowClient()
    if model_uri and model_uri.startswith("runs:/"):
        run_id = model_uri.split("/")[1]
    if model_uri is None:
        run_id = run_id or _select_run_id(client, settings)
        model_uri = f"runs:/{run_id}/model"

    pipeline = mlflow.sklearn.load_model(model_uri)
    details = _run_details(client, run_id) if run_id else {}
    columns = _feature_columns(run_id) if run_id else {}
    return ModelBundle(
        pipeline=pipeline,
        source="mlflow",
        model_uri=model_uri,
        run_id=run_id,
        run_name=details.get("run_name"),
        metrics=details.get("metrics", {}),
        params=details.get("params", {}),
        tags=details.get("tags", {}),
        input_columns=columns.get("input_columns", []),
        excluded_constant_columns=columns.get("excluded_constant_columns", []),
    )
