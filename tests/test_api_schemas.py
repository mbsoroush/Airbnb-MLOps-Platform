"""The hand-written request model against the dataset's column contract (needs `serve`)."""
import typing

import pytest
from pydantic import ValidationError

from airbnb_ops.features.build import build_feature_dataset
from airbnb_ops.features.config import FeatureConfig
from airbnb_ops.serving.contract import FEATURE_COLUMNS, FORBIDDEN_FIELDS, NULLABLE_FIELDS
from airbnb_ops.serving.examples import EXAMPLE_RECORD
from airbnb_ops.serving.schemas import BatchPredictionRequest, ListingFeatures, ModelInfoResponse
from api_support import make_bundle, make_service
from features_reference import FakeReader, load_core_frames

FIELDS = ListingFeatures.model_fields
NON_NULLABLE = [c for c in FEATURE_COLUMNS if c not in NULLABLE_FIELDS]


def _errors(**changes):
    payload = {**EXAMPLE_RECORD, **changes}
    with pytest.raises(ValidationError) as caught:
        ListingFeatures(**payload)
    return caught.value.errors()


def test_fields_and_their_order_match_the_contract():
    assert list(FIELDS) == list(FEATURE_COLUMNS)


def test_every_field_is_required_and_nullability_follows_the_contract():
    for name, field in FIELDS.items():
        assert field.is_required(), name
        nullable = type(None) in typing.get_args(field.annotation)
        assert nullable == (name in NULLABLE_FIELDS), name


def test_the_schema_matches_the_metadata_of_a_built_dataset(mini_city_ml, tmp_path):
    build_feature_dataset(
        FakeReader(load_core_frames(mini_city_ml)), FeatureConfig(dataset_version="t"), tmp_path
    )
    import json

    meta = json.loads((tmp_path / "listing_availability_features_t_metadata.json").read_text())
    assert list(FIELDS) == meta["model_input_columns"]
    schema_nullable = [n for n, f in FIELDS.items() if type(None) in typing.get_args(f.annotation)]
    assert schema_nullable == meta["nullable_model_inputs"]
    assert not set(meta["forbidden_model_inputs"]) & set(FIELDS)
    assert set(FORBIDDEN_FIELDS) == set(meta["forbidden_model_inputs"])


def test_the_example_is_valid_and_keeps_the_field_order():
    assert list(ListingFeatures(**EXAMPLE_RECORD).model_dump()) == list(FEATURE_COLUMNS)
    assert ListingFeatures.model_json_schema()["additionalProperties"] is False


@pytest.mark.parametrize("field", FORBIDDEN_FIELDS)
def test_every_forbidden_field_is_rejected(field):
    (error,) = _errors(**{field: 1})
    assert error["type"] == "extra_forbidden" and error["loc"] == (field,)


def test_unknown_and_missing_fields_are_rejected():
    assert _errors(colour="red")[0]["type"] == "extra_forbidden"
    payload = {k: v for k, v in EXAMPLE_RECORD.items() if k != "beds"}
    with pytest.raises(ValidationError) as caught:
        ListingFeatures(**payload)
    assert caught.value.errors()[0]["type"] == "missing"


@pytest.mark.parametrize("field,value", [
    ("accommodates", "2"), ("accommodates", 2.0), ("accommodates", True),
    ("listing_price", "145.0"), ("instant_bookable", "true"), ("instant_bookable", 1),
    ("room_type", 5), ("host_is_superhost", "yes"),
])
def test_types_are_strict(field, value):
    assert _errors(**{field: value})[0]["loc"] == (field,)


def test_whole_numbers_are_accepted_for_float_fields():
    assert ListingFeatures(**{**EXAMPLE_RECORD, "listing_price": 145}).listing_price == 145.0


@pytest.mark.parametrize("field", NULLABLE_FIELDS)
def test_nullable_fields_accept_null(field):
    assert getattr(ListingFeatures(**{**EXAMPLE_RECORD, field: None}), field) is None


@pytest.mark.parametrize("field", NON_NULLABLE)
def test_required_fields_reject_null(field):
    assert _errors(**{field: None})[0]["loc"] == (field,)


@pytest.mark.parametrize("field,value", [
    ("accommodates", -1), ("listing_price", -5.0), ("days_since_last_review", -1.0),
    ("available_rate_last_30d", 1.01), ("available_rate_last_90d", -0.1),
])
def test_ranges_are_enforced(field, value):
    assert _errors(**{field: value})[0]["loc"] == (field,)


def test_batch_size_is_between_1_and_100():
    one = {"records": [EXAMPLE_RECORD]}
    assert len(BatchPredictionRequest(**one).records) == 1
    assert len(BatchPredictionRequest(records=[EXAMPLE_RECORD] * 100).records) == 100
    for records, kind in (([], "too_short"), ([EXAMPLE_RECORD] * 101, "too_long")):
        with pytest.raises(ValidationError) as caught:
            BatchPredictionRequest(records=records)
        assert caught.value.errors()[0]["type"] == kind


def test_a_bad_record_in_a_batch_is_located_by_index():
    bad = {**EXAMPLE_RECORD, "high_demand_proxy": 1}
    with pytest.raises(ValidationError) as caught:
        BatchPredictionRequest(records=[EXAMPLE_RECORD, bad])
    assert caught.value.errors()[0]["loc"] == ("records", 1, "high_demand_proxy")


def test_the_model_info_response_covers_what_the_service_reports():
    info = make_service(make_bundle()).info()
    assert set(info) == set(ModelInfoResponse.model_fields)
    assert ModelInfoResponse(**info).run_id == "abc123"
