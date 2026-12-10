"""
Unit tests for backend/app/api/routes/deployment.py helpers.

Focuses on the request-shaping logic that guards the prediction endpoints:
  - _build_prediction_frame() — raw feature expansion, label encoding,
    OHE dummies, correlated/polynomial/log-transform/feature-selection
    replay, and error paths
  - _hash_api_key() / _api_key_preview()
  - _rule_based_plain_english() explanation fallback
  - _validate_input_schema() for dictionary and existing YAML schemas

No database, Redis, or network is required — everything runs on dicts
and DataFrames.

The fixtures mirror the real model package produced by
`data_cleaner_agent` / `explainer_agent` in backend/ml/agents.py:
categorical features are one-hot (dummy cols city_mumbai, ... when
≤10 categories) or label-encoded IN PLACE (column keeps its raw name,
values become class indices).
"""

from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
from fastapi import HTTPException

from app.api.routes.deployment import (
    _api_key_preview,
    _build_prediction_frame,
    _generate_plain_english,
    _hash_api_key,
    _rule_based_plain_english,
    _validate_input_schema,
)
from app.services import llm
from ml.agents import data_cleaner_agent
from ml.input_schema import build_input_schema


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_package(**overrides) -> dict:
    """
    Mimics the pickled model package for a dataset with one numeric
    feature (`age`) and one label-encoded categorical feature (`city`,
    encoded in place → classes ['delhi', 'mumbai', 'pune']).
    """
    package = {
        "model": None,
        "scaler": None,
        "features": ["age", "city"],
        "target": "churn",
        "problem_type": "classification",
        "model_name": "Random Forest",
        "cleaning_report": {
            "raw_feature_columns": ["age", "city"],
            "cleaned_feature_columns": ["age", "city"],
            "fill_values": {"age": 35.0, "city": "delhi"},
            "feature_dtypes": {"age": "numeric", "city": "categorical"},
            "ohe_dummy_columns": {},
            "label_classes": {"city": ["delhi", "mumbai", "pune"]},
            "target_classes": ["no", "yes"],
            "input_schema": {},
        },
        "engineering_report": {},
    }
    package.update(overrides)
    return package


# ---------------------------------------------------------------------------
# _build_prediction_frame — direct feature path
# ---------------------------------------------------------------------------

class TestBuildPredictionFrameDirectPath:
    def test_all_engineered_features_present_uses_direct_path(self):
        package = make_package()
        df = _build_prediction_frame(package, {"age": 40, "city": 1})
        assert list(df.columns) == ["age", "city"]
        assert df.iloc[0]["age"] == 40.0
        assert df.iloc[0]["city"] == 1.0

    def test_values_coerced_to_float(self):
        package = make_package()
        df = _build_prediction_frame(package, {"age": "42", "city": "2"})
        assert df.iloc[0]["age"] == 42.0
        assert df.iloc[0]["city"] == 2.0

    def test_column_order_matches_training_features(self):
        package = make_package(features=["city", "age"])
        df = _build_prediction_frame(package, {"age": 40, "city": 1})
        assert list(df.columns) == ["city", "age"]


# ---------------------------------------------------------------------------
# _build_prediction_frame — raw feature reconstruction path
# ---------------------------------------------------------------------------

class TestBuildPredictionFrameRawPath:
    def test_missing_raw_feature_raises_400(self):
        # No fill values stored → nothing to impute with → 400.
        package = make_package()
        package["cleaning_report"]["fill_values"] = {}
        with pytest.raises(HTTPException) as exc:
            _build_prediction_frame(package, {"age": 40})  # no "city"
        assert exc.value.status_code == 400
        assert "city" in str(exc.value.detail)

    def test_label_encoded_categorical_maps_to_class_index(self):
        package = make_package()
        df = _build_prediction_frame(package, {"age": 40, "city": "pune"})
        assert df.iloc[0]["city"] == 2.0  # index of "pune" in label_classes

    def test_unknown_category_raises_400(self):
        package = make_package()
        with pytest.raises(HTTPException) as exc:
            _build_prediction_frame(package, {"age": 40, "city": "paris"})
        assert exc.value.status_code == 400
        assert "paris" in str(exc.value.detail)

    def test_missing_categorical_filled_from_training_fill_values(self):
        package = make_package()
        # "city" absent → fill_value "delhi" → class index 0
        df = _build_prediction_frame(package, {"age": 40})
        assert df.iloc[0]["city"] == 0.0

    def test_missing_numeric_filled_from_training_fill_values(self):
        package = make_package()
        df = _build_prediction_frame(
            package, {"city": "mumbai"}  # "age" absent → fill_value 35.0
        )
        assert df.iloc[0]["age"] == 35.0

    def test_non_numeric_value_for_numeric_feature_raises_400(self):
        package = make_package()
        with pytest.raises(HTTPException) as exc:
            _build_prediction_frame(package, {"age": "forty", "city": "pune"})
        assert exc.value.status_code == 400
        assert "numeric" in str(exc.value.detail)

    def test_row_dict_defaults_missing_cleaned_columns_to_zero(self):
        package = make_package(
            cleaning_report={
                "raw_feature_columns": ["age", "city"],
                "cleaned_feature_columns": ["age", "city", "extra_col"],
                "fill_values": {},
                "feature_dtypes": {},
                "ohe_dummy_columns": {},
                "label_classes": {"city": ["delhi", "mumbai", "pune"]},
                "target_classes": [],
                "input_schema": {},
            },
            features=["age", "city", "extra_col"],
        )
        df = _build_prediction_frame(package, {"age": 40, "city": "delhi"})
        assert df.iloc[0]["extra_col"] == 0.0


# ---------------------------------------------------------------------------
# _build_prediction_frame — engineering replay
# ---------------------------------------------------------------------------

class TestBuildPredictionFrameEngineeringReplay:
    def test_correlated_dropped_columns_are_removed(self):
        package = make_package(
            engineering_report={"correlated_dropped": ["age"]},
            features=["city"],
        )
        df = _build_prediction_frame(package, {"age": 40, "city": "pune"})
        assert "age" not in df.columns
        assert list(df.columns) == ["city"]

    def test_polynomial_interaction_features_recomputed(self):
        # Real report shape: polynomial_feature_names holds ONLY the new
        # interaction columns (n_inputs=2 → C(2,2)=1 interaction term).
        package = make_package(
            engineering_report={
                "polynomial_input_columns": ["age", "city"],
                "polynomial_feature_names": ["poly_0"],
            },
            features=["age", "city", "poly_0"],
        )
        df = _build_prediction_frame(package, {"age": 2.0, "city": "delhi"})
        # city=delhi → class index 0 → interaction 2.0 * 0.0 = 0.0
        assert df.iloc[0]["poly_0"] == 0.0

        df2 = _build_prediction_frame(package, {"age": 3.0, "city": "mumbai"})
        # city=mumbai → class index 1 → interaction 3.0 * 1.0 = 3.0
        assert df2.iloc[0]["poly_0"] == 3.0

    def test_log_transform_replayed(self):
        package = make_package(
            engineering_report={"log_transformed": ["age"]},
        )
        df = _build_prediction_frame(package, {"age": float(np.e - 1), "city": "delhi"})
        assert df.iloc[0]["age"] == pytest.approx(1.0)  # log1p(e-1) == 1.0

    def test_selected_columns_reorder_and_fill(self):
        package = make_package(
            engineering_report={"selected_columns": ["city", "age", "ghost"]},
            features=["city", "age", "ghost"],
        )
        df = _build_prediction_frame(package, {"age": 40, "city": "mumbai"})
        assert list(df.columns) == ["city", "age", "ghost"]
        assert df.iloc[0]["ghost"] == 0.0
        assert df.iloc[0]["age"] == 40.0


# ---------------------------------------------------------------------------
# _build_prediction_frame — OHE path
# ---------------------------------------------------------------------------

class TestBuildPredictionFrameOHE:
    def test_one_hot_expansion_sets_correct_dummy(self):
        package = make_package(
            cleaning_report={
                "raw_feature_columns": ["age", "city"],
                "cleaned_feature_columns": ["age", "city_delhi", "city_mumbai", "city_pune"],
                "fill_values": {"age": 35.0, "city": "delhi"},
                "feature_dtypes": {"age": "numeric", "city": "categorical"},
                "ohe_dummy_columns": {
                    "city": ["city_delhi", "city_mumbai", "city_pune"]
                },
                "label_classes": {},
                "target_classes": ["no", "yes"],
                "input_schema": {},
            },
            features=["age", "city_delhi", "city_mumbai", "city_pune"],
        )
        df = _build_prediction_frame(package, {"age": 30, "city": "mumbai"})
        assert df.iloc[0]["city_mumbai"] == 1.0
        assert df.iloc[0]["city_delhi"] == 0.0
        assert df.iloc[0]["city_pune"] == 0.0


# ---------------------------------------------------------------------------
# Input schema validation
# ---------------------------------------------------------------------------

class TestValidateInputSchema:
    def test_empty_schema_is_noop(self):
        _validate_input_schema({}, {"age": 40})  # must not raise

    def test_numeric_input_within_range_passes(self):
        schema = {"age": {"dtype": "numeric", "min": 0, "max": 120}}
        _validate_input_schema(schema, {"age": 40})  # within range

    def test_out_of_range_numeric_raises_400(self):
        schema = {"age": {"dtype": "numeric", "min": 0, "max": 120}}
        with pytest.raises(HTTPException) as exc:
            _validate_input_schema(schema, {"age": 999})
        assert exc.value.status_code == 400

    def test_disallowed_category_raises_400(self):
        schema = {"city": {"dtype": "category", "allowed": ["delhi", "pune"]}}
        with pytest.raises(HTTPException) as exc:
            _validate_input_schema(schema, {"city": "paris"})
        assert exc.value.status_code == 400

    def test_existing_yaml_schema_still_validates_predictions(self):
        schema = build_input_schema({
            "age": {"dtype": "numeric", "min": 20, "max": 40},
            "city": {"dtype": "category", "allowed": ["01", "10"]},
        }).to_yaml()

        _validate_input_schema(schema, {"age": "30", "city": "01"})
        _validate_input_schema(schema, {"city": "10"})

        for inputs, column in [({"age": 99}, "age"), ({"city": "03"}, "city")]:
            with pytest.raises(HTTPException) as exc:
                _validate_input_schema(schema, inputs)
            assert exc.value.status_code == 400
            assert exc.value.detail["failures"][0]["column"] == column

    def test_training_stores_dictionary_schema_used_by_prediction(self):
        cleaned = data_cleaner_agent({
            "raw_df": pd.DataFrame({
                "age": [20, 30, 40], "city": ["01", "10", "02"], "target": [0, 1, 0],
            }),
            "target_column": "target",
            "llm_strategy": {"high_cardinality_columns": ["city"]},
            "logs": [],
        })
        report = cleaned["cleaning_report"]
        assert report["input_schema"] == {
            "age": {"dtype": "numeric", "min": 20.0, "max": 40.0},
            "city": {"dtype": "category", "allowed": ["01", "02", "10"]},
        }
        package = make_package(cleaning_report=report)

        assert _build_prediction_frame(package, {"age": "30", "city": "01"}).iloc[0].to_dict() == {
            "age": 30.0, "city": 0.0,
        }
        assert _build_prediction_frame(package, {"city": "10"}).iloc[0]["age"] == 30.0

        for inputs, field in [({"age": "30kg"}, "age"), ({"age": 99}, "age"), ({"city": "03"}, "city")]:
            with pytest.raises(HTTPException) as exc:
                _build_prediction_frame(package, inputs)
            assert exc.value.status_code == 400
            assert exc.value.detail["failures"][0]["column"] == field


# ---------------------------------------------------------------------------
# API-key helpers
# ---------------------------------------------------------------------------

class TestAPIKeyHelpers:
    def test_hash_api_key_is_sha256_hex(self):
        h = _hash_api_key("al_live_abc123")
        assert len(h) == 64
        assert all(c in "0123456789abcdef" for c in h)

    def test_hash_api_key_is_deterministic(self):
        assert _hash_api_key("same") == _hash_api_key("same")
        assert _hash_api_key("same") != _hash_api_key("other")

    def test_preview_masks_live_key(self):
        preview = _api_key_preview("al_live_1234567890abcdef1234")
        assert preview.startswith("al_live_")
        assert "..." in preview
        assert "1234567890abcdef1234" not in preview

    def test_preview_hides_non_live_strings_entirely(self):
        assert _api_key_preview("some-hash-value") == "al_live_...hidden"


# ---------------------------------------------------------------------------
# _rule_based_plain_english
# ---------------------------------------------------------------------------

class TestRuleBasedPlainEnglish:
    SHAP = [
        {"feature": "age", "value": 45.0, "magnitude": 0.31, "direction": "increases"},
        {"feature": "city", "value": 2.0, "magnitude": 0.12, "direction": "decreases"},
    ]

    def test_classification_with_factors(self):
        text = _rule_based_plain_english(1, self.SHAP, "classification", "churn", 0.87)
        assert "class 1" in text
        assert "87.0%" in text
        assert "age" in text

    def test_classification_without_factors(self):
        text = _rule_based_plain_english(1, [], "classification", "churn", 0.5)
        assert "class 1" in text
        assert "50.0%" in text

    def test_regression_with_factors(self):
        text = _rule_based_plain_english(12.3456, self.SHAP, "regression", "price")
        assert "price = 12.3456" in text
        assert "age" in text

    def test_regression_without_factors(self):
        text = _rule_based_plain_english(3.14, [], "regression", "price")
        assert text == "The model predicted price = 3.1400."

    def test_zero_magnitude_factors_are_ignored(self):
        shap = [{"feature": "noise", "value": 1.0, "magnitude": 0.0, "direction": "increases"}]
        text = _rule_based_plain_english(1, shap, "classification", "churn", 0.9)
        assert "noise" not in text

    def test_llm_uses_evaluation_metrics_and_falls_back_on_provider_failure(self, monkeypatch):
        chat = Mock()
        chat.invoke.return_value.content = "This customer is likely to leave. Their age raised the estimate."
        monkeypatch.setattr(llm, "is_llm_available", lambda: True)
        monkeypatch.setattr(llm, "_build_chat", lambda: chat)
        args = (1, self.SHAP, "classification", "churn", 0.87)
        kwargs = {"model_name": "Random Forest", "model_metrics": {"accuracy": 0.91, "f1_score": 0.89}}

        assert _generate_plain_english(*args, **kwargs) == chat.invoke.return_value.content
        prompt = chat.invoke.call_args.args[0]
        for text in ("Random Forest", "churn", "accuracy=0.91", "f1_score=0.89", "age = 45.0", "87.0%"):
            assert text in prompt

        chat.invoke.side_effect = TimeoutError("provider unavailable")
        assert _generate_plain_english(*args, **kwargs) == _rule_based_plain_english(*args)
