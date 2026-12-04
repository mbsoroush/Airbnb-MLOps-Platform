"""The request contract and a readable summary of validation errors (pure, no web framework).

The lists come from the same module that writes the dataset metadata, so the API, the dataset
and the model pipeline cannot disagree about the 26 inputs.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..features.config import FORBIDDEN_MODEL_INPUTS, MODEL_INPUT_COLUMNS, NULLABLE_COLUMNS

FEATURE_COLUMNS: tuple[str, ...] = tuple(MODEL_INPUT_COLUMNS)
FORBIDDEN_FIELDS: tuple[str, ...] = tuple(FORBIDDEN_MODEL_INPUTS)
NULLABLE_FIELDS: tuple[str, ...] = tuple(NULLABLE_COLUMNS)


def _field_and_index(loc: Sequence[Any]) -> tuple[str | None, int | None]:
    parts = [p for p in loc if p != "body"]
    field = next((p for p in reversed(parts) if isinstance(p, str)), None)
    index = next((p for p in parts if isinstance(p, int) and not isinstance(p, bool)), None)
    return field, index


def summarize_validation_errors(errors: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Group Pydantic errors into forbidden / unknown / missing / invalid fields.

    The summary never repeats the values that were sent; the original errors are kept by the
    caller in `detail`.
    """
    forbidden: set[str] = set()
    unknown: set[str] = set()
    missing: set[str] = set()
    invalid: list[dict[str, Any]] = []
    for error in errors:
        field, index = _field_and_index(error.get("loc", ()))
        kind = error.get("type", "")
        if kind == "extra_forbidden" and field is not None:
            (forbidden if field in FORBIDDEN_FIELDS else unknown).add(field)
        elif kind == "missing" and field is not None:
            missing.add(field)
        elif kind == "json_invalid":
            invalid.append({"field": None, "record_index": None,
                            "problem": "the request body is not valid JSON"})
        else:
            invalid.append({"field": field, "record_index": index,
                            "problem": str(error.get("msg", "invalid value"))})

    parts: list[str] = []
    if forbidden:
        parts.append(
            "Forbidden fields (audit, label-window or target columns, or identity keys) are "
            f"not accepted as model input: {', '.join(sorted(forbidden))}."
        )
    if unknown:
        parts.append(f"Unknown fields: {', '.join(sorted(unknown))}.")
    if missing:
        parts.append(f"Missing required fields: {', '.join(sorted(missing))}.")
    if invalid:
        names = sorted({str(item["field"]) for item in invalid if item["field"]})
        parts.append("Invalid values" + (f" for: {', '.join(names)}." if names else "."))
    return {
        "message": " ".join(parts) or "The request is not valid.",
        "forbidden_fields": sorted(forbidden),
        "unknown_fields": sorted(unknown),
        "missing_fields": sorted(missing),
        "invalid_fields": invalid,
    }
