from airbnb_ops.features.config import (
    FORBIDDEN_MODEL_INPUTS,
    MODEL_INPUT_COLUMNS,
    NULLABLE_COLUMNS,
)
from airbnb_ops.serving.contract import (
    FEATURE_COLUMNS,
    FORBIDDEN_FIELDS,
    NULLABLE_FIELDS,
    summarize_validation_errors,
)


def test_the_contract_is_the_dataset_contract():
    assert FEATURE_COLUMNS == tuple(MODEL_INPUT_COLUMNS) and len(FEATURE_COLUMNS) == 26
    assert FORBIDDEN_FIELDS == tuple(FORBIDDEN_MODEL_INPUTS)
    assert NULLABLE_FIELDS == tuple(NULLABLE_COLUMNS)
    assert set(NULLABLE_FIELDS) <= set(FEATURE_COLUMNS)
    assert not set(FORBIDDEN_FIELDS) & set(FEATURE_COLUMNS)


def test_the_scaffold_forbidden_fields_are_all_covered():
    scaffold = {"listing_id", "cutoff_date", "dataset_version",
                "future_calendar_days_observed_30d", "future_available_days_30d",
                "future_available_rate_30d", "high_demand_proxy"}
    assert scaffold <= set(FORBIDDEN_FIELDS)


def _error(kind, *loc, msg="problem"):
    return {"type": kind, "loc": ("body", *loc), "msg": msg, "input": "SECRET-VALUE"}


def test_forbidden_unknown_and_missing_fields_are_named():
    summary = summarize_validation_errors([
        _error("extra_forbidden", "high_demand_proxy"),
        _error("extra_forbidden", "future_available_rate_30d"),
        _error("extra_forbidden", "colour"),
        _error("missing", "listing_price"),
    ])
    assert summary["forbidden_fields"] == ["future_available_rate_30d", "high_demand_proxy"]
    assert summary["unknown_fields"] == ["colour"]
    assert summary["missing_fields"] == ["listing_price"]
    assert "Forbidden fields" in summary["message"] and "high_demand_proxy" in summary["message"]
    assert "Missing required fields: listing_price" in summary["message"]


def test_invalid_values_report_field_and_record_index_without_echoing_input():
    summary = summarize_validation_errors([
        _error("int_type", "records", 3, "accommodates",
               msg="Input should be a valid integer"),
        _error("greater_than_equal", "listing_price", msg="Input should be >= 0"),
    ])
    assert summary["invalid_fields"][0] == {
        "field": "accommodates", "record_index": 3, "problem": "Input should be a valid integer"}
    assert summary["invalid_fields"][1]["record_index"] is None
    assert "SECRET-VALUE" not in str(summary)
    assert "Invalid values for: accommodates, listing_price" in summary["message"]


def test_batch_errors_name_the_forbidden_field_inside_a_record():
    summary = summarize_validation_errors(
        [_error("extra_forbidden", "records", 1, "listing_id")])
    assert summary["forbidden_fields"] == ["listing_id"]


def test_malformed_json_and_empty_input_get_a_clear_message():
    summary = summarize_validation_errors([_error("json_invalid", 0)])
    assert "not valid JSON" in summary["invalid_fields"][0]["problem"]
    assert summarize_validation_errors([])["message"] == "The request is not valid."


def test_too_many_records_is_an_invalid_field_named_records():
    summary = summarize_validation_errors([_error("too_long", "records", msg="too long")])
    assert summary["invalid_fields"][0]["field"] == "records"
