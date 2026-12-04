"""Export the selected model to a folder the API can serve without an MLflow server."""
from __future__ import annotations

from pathlib import Path

from .bundle import write_export
from .mlflow_source import load_mlflow_bundle
from .settings import ServingSettings


def export_selected_model(
    settings: ServingSettings, output_dir: Path, run_id: str | None = None
) -> Path:
    """Load the run tagged selected_for_serving (or `run_id`) and write it to `output_dir`."""
    bundle = load_mlflow_bundle(settings, run_id=run_id)
    return write_export(bundle, Path(output_dir), settings.tracking_uri)
