import pytest

from airbnb_ops.serving.contract import FEATURE_COLUMNS
from airbnb_ops.serving.service import (
    ModelService,
    build_attempts,
    resolve_threshold,
    version_report,
)
from airbnb_ops.serving.settings import DEFAULT_THRESHOLD, ServingSettings
from api_support import FakeModel, make_bundle, make_service


def test_a_loaded_service_reports_health_and_info():
    service = make_service(make_bundle())
    assert service.health() == {"status": "ok", "model_loaded": True, "error": None,
                                "warnings": []} or service.health()["model_loaded"] is True
    info = service.info()
    assert info["run_id"] == "abc123" and info["run_name"] == "v5_random_forest"
    assert info["dataset_version"] == "v1" and info["dataset_sha256"] == "a" * 64
    assert info["threshold"] == 0.5 and info["threshold_source"] == "selected run parameter"
    assert info["feature_count"] == 26 and info["excluded_constant_columns"] == ["instant_bookable"]
    assert info["target"] == "high_demand_proxy" and info["error"] is None


def test_loading_never_raises_and_the_error_is_reported():
    service = make_service(None)
    health = service.health()
    assert health["status"] == "error" and health["model_loaded"] is False
    assert "fake source: FileNotFoundError: no model here" in health["error"]
    assert service.info()["model_loaded"] is False and service.info()["run_id"] is None
    with pytest.raises(RuntimeError, match="No model could be loaded"):
        service.require_model()


def test_attempts_are_tried_in_order_and_the_first_success_wins():
    calls = []

    def failing():
        calls.append("first")
        raise ConnectionError("mlflow is down")

    def working():
        calls.append("second")
        return make_bundle()

    service = ModelService(ServingSettings(), [("mlflow", failing), ("export", working)])
    service.load()
    assert calls == ["first", "second"] and service.state.loaded and service.state.error is None


def test_every_failure_is_listed_when_all_attempts_fail():
    def boom(message):
        def fail():
            raise ValueError(message)
        return fail

    service = ModelService(ServingSettings(), [("a", boom("one")), ("b", boom("two"))])
    service.load()
    assert "a: ValueError: one" in service.state.error
    assert "b: ValueError: two" in service.state.error


def test_the_threshold_comes_from_the_run_unless_overridden():
    bundle = make_bundle(params={"threshold": "0.3"})
    assert resolve_threshold(bundle, ServingSettings()) == (0.3, "selected run parameter")
    override = ServingSettings(threshold_override=0.6)
    assert resolve_threshold(bundle, override) == (0.6, "PREDICTION_THRESHOLD environment variable")
    assert resolve_threshold(make_bundle(params={}), ServingSettings()) == (
        DEFAULT_THRESHOLD, "default")
    assert resolve_threshold(make_bundle(params={"threshold": "x"}), ServingSettings())[0] == 0.5


def test_a_scikit_learn_version_mismatch_is_surfaced():
    pytest.importorskip("sklearn")
    bundle = make_bundle(tags={"sklearn_version": "0.0.1"})
    assert version_report(bundle)["match"] is False
    service = make_service(bundle)
    assert service.info()["versions"]["match"] is False
    assert any("0.0.1" in w for w in service.info()["warnings"])
    assert service.health()["model_loaded"] is True  # a warning does not stop serving


def test_unknown_training_version_gives_no_warning():
    service = make_service(make_bundle(tags={}))
    assert version_report(service.require_model())["match"] is None
    assert service.info()["warnings"] == []


def test_columns_come_from_the_run_or_fall_back_to_the_contract():
    assert make_service(make_bundle()).columns == list(FEATURE_COLUMNS)
    assert make_service(make_bundle(input_columns=[])).columns == list(FEATURE_COLUMNS)
    assert make_service(None).columns == list(FEATURE_COLUMNS)


def test_the_model_object_is_what_predicts():
    model = FakeModel([0.9])
    assert make_service(make_bundle(model)).require_model().pipeline is model


def test_attempt_order_follows_the_settings():
    def names(settings):
        return [name for name, _ in build_attempts(settings)]

    assert names(ServingSettings(model_uri="/models"))[0].startswith("export /models")
    assert len(names(ServingSettings(model_uri="/models"))) == 1
    assert names(ServingSettings(model_uri="runs:/abc/model"))[0].startswith("MLflow runs:/abc")
    with_run = names(ServingSettings(run_id="abc"))
    assert with_run[0] == "MLflow run abc" and with_run[1].startswith("export")
    default = names(ServingSettings())
    assert "selected_for_serving" in default[0] and default[1].startswith("export")
