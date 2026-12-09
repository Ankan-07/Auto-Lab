"""
Unit tests for backend/ml/pipeline.py

Covers the pure, deterministic helper functions of the training pipeline:
  - detect_problem_type()
  - clean_data()
  - engineer_features() edge cases
  - get_classifiers() / get_regressors() / get_tuning_params()

Heavy end-to-end training (train_models / tune_top_models) is intentionally
NOT covered here — those belong to integration tests.
"""

import numpy as np
import pandas as pd
import pytest

from ml.pipeline import (
    clean_data,
    detect_problem_type,
    engineer_features,
    get_classifiers,
    get_regressors,
    get_tuning_params,
)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------

@pytest.fixture
def clean_df() -> pd.DataFrame:
    """Small tidy classification dataset with a categorical feature."""
    rng = np.random.RandomState(42)
    n = 60
    return pd.DataFrame(
        {
            "age": rng.randint(18, 70, size=n).astype(float),
            "income": rng.normal(50_000, 12_000, size=n).round(2),
            "city": rng.choice(["delhi", "mumbai", "pune"], size=n),
            "churn": rng.choice(["yes", "no"], size=n, p=[0.3, 0.7]),
        }
    )


# ---------------------------------------------------------------------------
# detect_problem_type
# ---------------------------------------------------------------------------

class TestDetectProblemType:
    def test_object_dtype_is_classification(self):
        y = pd.Series(["a", "b", "a", "b"])
        assert detect_problem_type(y) == "classification"

    def test_few_unique_integers_is_classification(self):
        y = pd.Series([0, 1, 1, 0, 1, 0] * 20)  # 2 unique out of 120
        assert detect_problem_type(y) == "classification"

    def test_many_unique_continuous_is_regression(self):
        y = pd.Series(np.random.RandomState(0).uniform(0, 1000, size=500))
        assert y.nunique() > 10
        assert detect_problem_type(y) == "regression"

    def test_binary_target_from_floats_is_classification(self):
        y = pd.Series([0.0, 1.0] * 100)
        assert detect_problem_type(y) == "classification"

    def test_low_unique_ratio_is_classification(self):
        # 4 unique values repeated over 500 rows → ratio 0.008 < 0.05
        y = pd.Series(np.repeat([1, 2, 3, 4], 125).astype(float))
        assert detect_problem_type(y) == "classification"


# ---------------------------------------------------------------------------
# clean_data
# ---------------------------------------------------------------------------

class TestCleanData:
    def test_drops_duplicate_rows(self):
        df = pd.DataFrame(
            {"a": [1.0, 2.0, 2.0, 3.0], "target": [0, 1, 1, 0]}
        )
        out = clean_data(df, "target")
        assert len(out) == 3

    def test_numeric_nans_filled_with_median(self):
        df = pd.DataFrame(
            {"a": [1.0, np.nan, 3.0, 5.0], "target": [0, 1, 0, 1]}
        )
        out = clean_data(df, "target")
        assert out["a"].isnull().sum() == 0
        assert out.loc[1, "a"] == 3.0  # median of [1, 3, 5]

    def test_categorical_nans_filled_then_label_encoded(self):
        df = pd.DataFrame(
            {"a": ["x", None, "x", "y"], "target": [0, 1, 0, 1]}
        )
        out = clean_data(df, "target")
        # clean_data fills the NaN with the mode, then label-encodes the
        # object column in place — so the output is numeric with 2 classes.
        assert out["a"].isnull().sum() == 0
        assert pd.api.types.is_numeric_dtype(out["a"])
        assert out["a"].nunique() == 2

    def test_object_features_are_label_encoded(self):
        df = pd.DataFrame(
            {"color": ["red", "green", "red", "blue"], "target": [0, 1, 0, 1]}
        )
        out = clean_data(df, "target")
        assert pd.api.types.is_numeric_dtype(out["color"])
        assert out["color"].nunique() == 3  # distinct categories preserved

    def test_object_target_is_label_encoded(self):
        df = pd.DataFrame(
            {"a": [1.0, 2.0, 3.0, 4.0], "target": ["yes", "no", "no", "yes"]}
        )
        out = clean_data(df, "target")
        assert pd.api.types.is_numeric_dtype(out["target"])
        # no data corruption: two distinct encoded classes remain
        assert out["target"].nunique() == 2

    def test_input_dataframe_not_mutated(self):
        df = pd.DataFrame(
            {"a": [1.0, np.nan, 3.0], "c": ["x", None, "y"], "target": [0, 1, 0]}
        )
        snapshot = df.copy()
        clean_data(df, "target")
        assert df["a"].isnull().sum() == 1
        assert df["c"].isnull().sum() == 1
        assert snapshot.equals(df)

    def test_log_callback_receives_progress_messages(self):
        df = pd.DataFrame(
            {"a": [1.0, 1.0, 2.0], "target": [0, 0, 1]}
        )
        messages = []
        out = clean_data(df, "target", log_callback=messages.append)
        assert len(out) == 2
        assert any("duplicate" in m.lower() for m in messages)
        assert messages[-1].startswith("Data cleaning complete")


# ---------------------------------------------------------------------------
# engineer_features
# ---------------------------------------------------------------------------

class TestEngineerFeatures:
    @staticmethod
    def _regression_df(n: int = 200, seed: int = 0) -> pd.DataFrame:
        rng = np.random.RandomState(seed)
        df = pd.DataFrame(
            {
                "f1": rng.normal(0, 1, n),
                "f2": rng.normal(0, 1, n),
                "f3": rng.normal(0, 1, n),
            }
        )
        df["target"] = (
            3.0 * df["f1"] + 2.0 * df["f2"] + rng.normal(0, 0.1, n)
        )
        return df

    def test_preserves_target_column_and_row_alignment(self):
        df = self._regression_df()
        out = engineer_features(df, "target", "regression", dataset_size=10_000)
        assert "target" in out.columns
        assert len(out) == len(df)  # no outlier removal at large dataset_size
        # Target values must stay aligned with their original rows.
        assert np.allclose(out["target"].to_numpy(), df["target"].to_numpy())

    def test_outlier_removal_on_small_datasets(self):
        df = self._regression_df(n=300)
        # Inject extreme outliers — far beyond the 3×IQR fence.
        df.loc[0, "f1"] = 1e9
        df.loc[1, "f2"] = -1e9
        out = engineer_features(df, "target", "regression", dataset_size=100)
        assert len(out) == len(df) - 2

    def test_no_outlier_removal_on_large_datasets(self):
        df = self._regression_df(n=100)
        df.loc[0, "f1"] = 1e9  # would be removed on a small dataset
        out = engineer_features(df, "target", "regression", dataset_size=10_000)
        assert len(out) == len(df)

    def test_highly_correlated_feature_dropped(self):
        df = self._regression_df(n=500)
        df["f1_copy"] = df["f1"] * 1.0 + 1e-12  # correlation ≈ 1.0
        out = engineer_features(df, "target", "regression", dataset_size=10_000)
        assert "f1_copy" not in out.columns
        assert "f1" in out.columns

    def test_polynomial_interaction_features_added_for_small_datasets(self):
        df = self._regression_df(n=100)  # < 2000 rows, 3 features ≤ 10
        out = engineer_features(df, "target", "regression", dataset_size=100)
        poly_cols = [c for c in out.columns if c.startswith("poly_")]
        # 3 numeric features → C(3,2) = 3 interaction terms
        assert len(poly_cols) == 3

    def test_no_polynomial_features_for_large_datasets(self):
        df = self._regression_df(n=100)
        out = engineer_features(df, "target", "regression", dataset_size=10_000)
        assert not [c for c in out.columns if c.startswith("poly_")]

    def test_skewed_nonnegative_feature_log_transformed(self):
        rng = np.random.RandomState(7)
        n = 5000  # large enough to skip outliers/poly paths
        df = pd.DataFrame(
            {"visits": rng.lognormal(mean=3.0, sigma=1.5, size=n)}
        )
        df["target"] = df["visits"] * 2.0
        out = engineer_features(df, "target", "regression", dataset_size=10_000)
        # Original column log-transformed in place (same name retained).
        assert "visits" in out.columns
        assert np.all(out["visits"].to_numpy() >= 0)

    def test_feature_count_capped_at_20_for_wide_data(self):
        rng = np.random.RandomState(3)
        n = 5000
        df = pd.DataFrame(
            rng.normal(size=(n, 25)), columns=[f"x{i}" for i in range(25)]
        )
        df["target"] = rng.normal(size=n)
        out = engineer_features(df, "target", "regression", dataset_size=10_000)
        assert len(out.columns) - 1 <= 20  # minus target

    def test_classification_target_survives_imbalanced_data(self):
        # 95:5 imbalance → SMOTE path (imbalanced-learn is installed).
        n, n_minor = 200, 10
        rng = np.random.RandomState(11)
        df = pd.DataFrame(
            {
                "a": rng.normal(size=n),
                "b": rng.normal(size=n),
            }
        )
        df["target"] = np.array([1] * n_minor + [0] * (n - n_minor))
        out = engineer_features(df, "target", "classification", dataset_size=100)
        assert "target" in out.columns
        counts = out["target"].value_counts()
        # Either SMOTE balanced the classes or ImportError path kept them —
        # in both cases the minority class must survive.
        assert counts.min() >= n_minor

    def test_log_callback_receives_stage_messages(self):
        df = self._regression_df(n=100)
        messages = []
        engineer_features(
            df, "target", "regression", dataset_size=100,
            log_callback=messages.append,
        )
        assert any("feature engineering" in m.lower() for m in messages)
        assert messages[-1].startswith("Feature engineering complete")


# ---------------------------------------------------------------------------
# Model / search-space factories
# ---------------------------------------------------------------------------

class TestModelFactories:
    def test_get_classifiers_small_dataset_includes_svm_and_adaboost(self):
        models = get_classifiers(999)
        assert "SVM (RBF)" in models
        assert "AdaBoost" in models
        assert "Random Forest" in models
        assert "XGBoost" in models

    def test_get_classifiers_large_dataset_excludes_svm_and_adaboost(self):
        models = get_classifiers(20_000)
        assert "SVM (RBF)" not in models
        assert "AdaBoost" not in models

    def test_get_regressors_small_dataset_includes_svr(self):
        models = get_regressors(500)
        assert "SVR" in models
        assert "Ridge" in models

    def test_get_regressors_large_dataset_excludes_svr(self):
        models = get_regressors(50_000)
        assert "SVR" not in models

    def test_get_tuning_params_classification_covers_top_models(self):
        params = get_tuning_params("classification")
        for name in ("Random Forest", "XGBoost", "LightGBM", "Gradient Boosting"):
            assert name in params
            assert isinstance(params[name], dict) and params[name]

    def test_get_tuning_params_regression_covers_top_models(self):
        params = get_tuning_params("regression")
        for name in ("Random Forest", "XGBoost", "Extra Trees"):
            assert name in params

    def test_tuning_params_are_hyperparameter_grids(self):
        params = get_tuning_params("classification")["Random Forest"]
        for key, values in params.items():
            assert isinstance(values, list) and len(values) >= 2
