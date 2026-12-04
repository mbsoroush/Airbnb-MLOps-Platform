"""Shared helpers for the serving tests: a fake model and a ready ModelService."""
from __future__ import annotations

import numpy as np

from airbnb_ops.serving.bundle import ModelBundle
from airbnb_ops.serving.contract import FEATURE_COLUMNS
from airbnb_ops.serving.service import ModelService
from airbnb_ops.serving.settings import ServingSettings


class FakeModel:
    """Has predict_proba and classes_ like a sklearn classifier, and records its inputs."""

    def __init__(self, probabilities=(0.7,), classes=(0, 1)):
        self.probabilities = list(probabilities)
        self.classes_ = np.array(classes)
        self.seen: list = []

    def predict_proba(self, X):
        self.seen.append(X.copy())
        positive = np.resize(np.array(self.probabilities, dtype=float), len(X))
        columns = {1: positive, 0: 1 - positive}
        return np.column_stack([columns[int(c)] for c in self.classes_])


def make_bundle(model=None, **overrides) -> ModelBundle:
    values = {
        "pipeline": model or FakeModel(),
        "source": "export",
        "model_uri": "/models/abc123",
        "run_id": "abc123",
        "run_name": "v5_random_forest",
        "metrics": {"roc_auc": 0.915, "cv_roc_auc": 0.921},
        "params": {"threshold": "0.5", "n_estimators": "300"},
        "tags": {
            "dataset_version": "v1",
            "dataset_sha256": "a" * 64,
            "cutoff_date": "2026-12-24",
            "leakage_status": "clean",
            "sklearn_version": "1.5.2",
        },
        "input_columns": list(FEATURE_COLUMNS),
        "excluded_constant_columns": ["instant_bookable"],
    }
    values.update(overrides)
    return ModelBundle(**values)


def make_service(bundle: ModelBundle | None = None, settings=None, load=True) -> ModelService:
    """A ModelService whose only attempt returns `bundle` (or fails when bundle is None)."""
    def attempt():
        if bundle is None:
            raise FileNotFoundError("no model here")
        return bundle

    service = ModelService(settings or ServingSettings(), [("fake source", attempt)])
    if load:
        service.load()
    return service
