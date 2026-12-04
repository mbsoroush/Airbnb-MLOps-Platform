"""Example requests: used for the Swagger example, the files in api_examples/ and the tests."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

EXAMPLE_RECORD: dict[str, Any] = {
    "room_type": "Entire home/apt",
    "property_type": "Entire rental unit",
    "neighbourhood_name": "Altstadt-Lehel",
    "accommodates": 2,
    "bedrooms": 1.0,
    "beds": 1.0,
    "bathrooms": 1.0,
    "listing_price": 145.0,
    "minimum_nights": 2,
    "maximum_nights": 365,
    "instant_bookable": False,
    "host_is_superhost": True,
    "host_listing_count": 1,
    "total_reviews_before_cutoff": 48.0,
    "unique_reviewers_before_cutoff": 47.0,
    "avg_comment_len_before_cutoff": 210.5,
    "max_comment_len_before_cutoff": 980.0,
    "days_since_last_review": 120.0,
    "available_days_last_90d": 61,
    "available_rate_last_90d": 0.6778,
    "avg_minimum_nights_calendar_last_90d": 2.0,
    "avg_maximum_nights_calendar_last_90d": 365.0,
    "available_days_last_30d": 22,
    "available_rate_last_30d": 0.7333,
    "avg_minimum_nights_calendar_last_30d": 2.0,
    "avg_maximum_nights_calendar_last_30d": 365.0,
}

EXAMPLE_BUSY_RECORD: dict[str, Any] = {
    **EXAMPLE_RECORD,
    "room_type": "Private room",
    "property_type": "Private room in rental unit",
    "neighbourhood_name": "Maxvorstadt",
    "accommodates": 1,
    "listing_price": 62.0,
    "minimum_nights": 1,
    "maximum_nights": 30,
    "instant_bookable": False,
    "host_is_superhost": False,
    "host_listing_count": 3,
    "total_reviews_before_cutoff": 5.0,
    "unique_reviewers_before_cutoff": 5.0,
    "avg_comment_len_before_cutoff": 120.0,
    "max_comment_len_before_cutoff": 300.0,
    "days_since_last_review": 400.0,
    "available_days_last_90d": 6,
    "available_rate_last_90d": 0.0667,
    "avg_minimum_nights_calendar_last_90d": 1.0,
    "avg_maximum_nights_calendar_last_90d": 30.0,
    "available_days_last_30d": 1,
    "available_rate_last_30d": 0.0333,
    "avg_minimum_nights_calendar_last_30d": 1.0,
    "avg_maximum_nights_calendar_last_30d": 30.0,
}


def example_files() -> dict[str, Any]:
    """The five request files that cover the API, by file name."""
    missing = {k: v for k, v in EXAMPLE_RECORD.items() if k != "listing_price"}
    return {
        "valid_predict_request.json": EXAMPLE_RECORD,
        "valid_batch_request.json": {"records": [EXAMPLE_RECORD, EXAMPLE_BUSY_RECORD]},
        "bad_request_missing_field.json": missing,
        "bad_request_wrong_type.json": {**EXAMPLE_RECORD, "accommodates": "large"},
        "bad_request_leakage_field.json": {**EXAMPLE_RECORD, "high_demand_proxy": 1},
    }


def write_example_files(directory: Path) -> list[Path]:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for name, payload in example_files().items():
        path = directory / name
        path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        written.append(path)
    return written
