import pytest

from airbnb_ops.serving.contract import FEATURE_COLUMNS
from airbnb_ops.serving.examples import EXAMPLE_BUSY_RECORD, EXAMPLE_RECORD
from airbnb_ops.serving.predictor import positive_class_scores, predict_rows, rows_to_frame
from api_support import FakeModel


def test_the_frame_has_exactly_the_training_column_order():
    shuffled = dict(reversed(list(EXAMPLE_RECORD.items())))
    frame = rows_to_frame([shuffled], FEATURE_COLUMNS)
    assert list(frame.columns) == list(FEATURE_COLUMNS) and len(frame) == 1
    assert frame.loc[0, "room_type"] == "Entire home/apt"


def test_nulls_stay_missing_for_the_pipeline_to_impute():
    row = {**EXAMPLE_RECORD, "listing_price": None, "days_since_last_review": None}
    frame = rows_to_frame([row], FEATURE_COLUMNS)
    assert frame["listing_price"].isna().all() and frame["days_since_last_review"].isna().all()


def test_a_row_that_does_not_match_the_contract_is_refused():
    with pytest.raises(ValueError, match="missing"):
        rows_to_frame([{k: v for k, v in EXAMPLE_RECORD.items() if k != "beds"}],
                      FEATURE_COLUMNS)
    with pytest.raises(ValueError, match="extra"):
        rows_to_frame([{**EXAMPLE_RECORD, "high_demand_proxy": 1}], FEATURE_COLUMNS)


def test_the_positive_class_is_found_through_classes_not_a_fixed_column():
    X = rows_to_frame([EXAMPLE_RECORD], FEATURE_COLUMNS)
    assert positive_class_scores(FakeModel([0.8], classes=(0, 1)), X)[0] == pytest.approx(0.8)
    assert positive_class_scores(FakeModel([0.8], classes=(1, 0)), X)[0] == pytest.approx(0.8)
    only_negative = FakeModel([0.8], classes=(0, 1))
    only_negative.classes_ = [0]
    assert positive_class_scores(only_negative, X)[0] == 0.0


def test_prediction_applies_the_threshold_and_labels_the_result():
    model = FakeModel([0.62, 0.40, 0.50])
    rows = [EXAMPLE_RECORD, EXAMPLE_BUSY_RECORD, EXAMPLE_RECORD]
    results = predict_rows(model, rows, FEATURE_COLUMNS, threshold=0.5)
    assert [r["prediction"] for r in results] == [1, 0, 1]  # 0.50 >= 0.50
    assert [r["prediction_label"] for r in results] == [
        "high_demand_proxy", "not_high_demand_proxy", "high_demand_proxy"]
    assert [r["probability"] for r in results] == [0.62, 0.4, 0.5]
    assert all(r["threshold"] == 0.5 for r in results)


def test_a_different_threshold_changes_the_decision_not_the_probability():
    low = predict_rows(FakeModel([0.45]), [EXAMPLE_RECORD], FEATURE_COLUMNS, 0.3)[0]
    high = predict_rows(FakeModel([0.45]), [EXAMPLE_RECORD], FEATURE_COLUMNS, 0.6)[0]
    assert (low["prediction"], high["prediction"]) == (1, 0)
    assert low["probability"] == high["probability"] == 0.45


def test_the_model_receives_one_frame_for_the_whole_batch_in_request_order():
    model = FakeModel([0.9, 0.1])
    predict_rows(model, [EXAMPLE_RECORD, EXAMPLE_BUSY_RECORD], FEATURE_COLUMNS, 0.5)
    assert len(model.seen) == 1
    assert model.seen[0]["accommodates"].tolist() == [2, 1]
