"""A loaded model plus what we know about it, and the offline export format (pure)."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EXPORT_FORMAT = 1
MODEL_FILE = "model.joblib"
INFO_FILE = "export.json"
POINTER_FILE = "selected.txt"


class ExportError(RuntimeError):
    """An exported model is missing, incomplete or does not match its recorded hash."""


@dataclass
class ModelBundle:
    pipeline: Any
    source: str  # "mlflow" or "export"
    model_uri: str
    run_id: str | None = None
    run_name: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    params: dict[str, Any] = field(default_factory=dict)
    tags: dict[str, Any] = field(default_factory=dict)
    input_columns: list[str] = field(default_factory=list)
    excluded_constant_columns: list[str] = field(default_factory=list)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_export(bundle: ModelBundle, root: Path, tracking_uri: str = "") -> Path:
    """Write `<root>/<run_id>/model.joblib` + `export.json` and point `<root>/selected.txt` at it.

    The folder can be mounted read-only into the API container, which then needs no MLflow.
    """
    import joblib

    if not bundle.run_id:
        raise ExportError("only a model with a run id can be exported")
    target = Path(root) / bundle.run_id
    target.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle.pipeline, target / MODEL_FILE)
    info = {
        "format_version": EXPORT_FORMAT,
        "run_id": bundle.run_id,
        "run_name": bundle.run_name,
        "model_sha256": sha256_file(target / MODEL_FILE),
        "source_tracking_uri": tracking_uri,
        "tags": bundle.tags,
        "params": bundle.params,
        "metrics": bundle.metrics,
        "input_columns": bundle.input_columns,
        "excluded_constant_columns": bundle.excluded_constant_columns,
    }
    (target / INFO_FILE).write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    (Path(root) / POINTER_FILE).write_text(bundle.run_id + "\n", encoding="utf-8")
    return target


def resolve_export_dir(path: Path) -> Path:
    """Accept an export folder or an export root that has a selected.txt pointer."""
    path = Path(path)
    if (path / MODEL_FILE).exists():
        return path
    pointer = path / POINTER_FILE
    if pointer.exists():
        run_id = pointer.read_text(encoding="utf-8").strip()
        if run_id and (path / run_id / MODEL_FILE).exists():
            return path / run_id
        raise ExportError(f"{pointer} points at {run_id!r}, which has no {MODEL_FILE}")
    raise ExportError(
        f"no exported model in {path}: expected {MODEL_FILE} or {POINTER_FILE}. "
        "Create one with `airbnb-ops export-model`."
    )


def load_export(path: Path) -> ModelBundle:
    """Load an exported model after checking its sha256 (pickle files are only loaded if they
    match the hash recorded at export time; only load exports you created yourself)."""
    import joblib

    folder = resolve_export_dir(path)
    info_path = folder / INFO_FILE
    if not info_path.exists():
        raise ExportError(f"{info_path} is missing")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    actual = sha256_file(folder / MODEL_FILE)
    if actual != info.get("model_sha256"):
        raise ExportError(
            f"{MODEL_FILE} in {folder} does not match the hash recorded at export time"
        )
    return ModelBundle(
        pipeline=joblib.load(folder / MODEL_FILE),
        source="export",
        model_uri=str(folder),
        run_id=info.get("run_id"),
        run_name=info.get("run_name"),
        metrics=info.get("metrics", {}),
        params=info.get("params", {}),
        tags=info.get("tags", {}),
        input_columns=info.get("input_columns", []),
        excluded_constant_columns=info.get("excluded_constant_columns", []),
    )
