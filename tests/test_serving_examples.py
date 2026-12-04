import json
from pathlib import Path

from airbnb_ops.serving.contract import FEATURE_COLUMNS, FORBIDDEN_FIELDS, NULLABLE_FIELDS
from airbnb_ops.serving.examples import (
    EXAMPLE_BUSY_RECORD,
    EXAMPLE_RECORD,
    example_files,
    write_example_files,
)

EXAMPLES = Path(__file__).parent.parent / "api_examples"


def test_the_committed_example_files_match_the_generator(tmp_path):
    write_example_files(tmp_path)
    for name in example_files():
        assert (tmp_path / name).read_bytes() == (EXAMPLES / name).read_bytes(), name


def test_example_records_have_exactly_the_contract_fields_in_order():
    for record in (EXAMPLE_RECORD, EXAMPLE_BUSY_RECORD):
        assert list(record) == list(FEATURE_COLUMNS)
        assert not set(record) & set(FORBIDDEN_FIELDS)
        assert all(record[c] is not None for c in FEATURE_COLUMNS if c not in NULLABLE_FIELDS)


def test_example_rates_are_consistent_with_their_day_counts():
    for r in (EXAMPLE_RECORD, EXAMPLE_BUSY_RECORD):
        assert abs(r["available_days_last_90d"] / 90 - r["available_rate_last_90d"]) < 1e-3
        assert abs(r["available_days_last_30d"] / 30 - r["available_rate_last_30d"]) < 1e-3


def test_the_bad_examples_each_break_exactly_one_rule():
    files = {name: json.loads((EXAMPLES / name).read_text()) for name in example_files()}
    assert "listing_price" not in files["bad_request_missing_field.json"]
    assert files["bad_request_wrong_type.json"]["accommodates"] == "large"
    assert files["bad_request_leakage_field.json"]["high_demand_proxy"] == 1
    assert len(files["valid_batch_request.json"]["records"]) == 2
