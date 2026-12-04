"""Turn validated rows into model input and model output into responses (pure)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from .settings import NEGATIVE_LABEL, POSITIVE_LABEL


def rows_to_frame(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> pd.DataFrame:
    """One DataFrame in exactly the training column order. None stays missing (the model
    pipeline casts and imputes), so the request path and the training path are identical."""
    for row in rows:
        absent = [c for c in columns if c not in row]
        extra = sorted(set(row) - set(columns))
        if absent or extra:
            raise ValueError(f"row does not match the contract: missing {absent}, extra {extra}")
    return pd.DataFrame([dict(row) for row in rows], columns=list(columns))


def positive_class_scores(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Probability of class 1, found through `classes_`, never a hard-coded column."""
    classes = list(model.classes_)
    if 1 not in classes:
        return np.zeros(len(X))
    return np.asarray(model.predict_proba(X))[:, classes.index(1)]


def predict_rows(
    model: Any, rows: Sequence[Mapping[str, Any]], columns: Sequence[str], threshold: float
) -> list[dict[str, Any]]:
    """One response dict per row: prediction, prediction_label, probability, threshold."""
    scores = positive_class_scores(model, rows_to_frame(rows, columns))
    return [
        {
            "prediction": int(score >= threshold),
            "prediction_label": POSITIVE_LABEL if score >= threshold else NEGATIVE_LABEL,
            "probability": round(float(score), 6),
            "threshold": float(threshold),
        }
        for score in scores
    ]
