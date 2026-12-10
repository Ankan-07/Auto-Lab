import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype


def finite_values(values: pd.Series) -> np.ndarray:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float, na_value=np.nan)
    return numeric[np.isfinite(numeric)]


def bucket_counts(values: np.ndarray, edges: list[float]) -> np.ndarray:
    if len(edges) == 1:
        value = edges[0]
        return np.array([
            np.count_nonzero(values < value),
            np.count_nonzero(values == value),
            np.count_nonzero(values > value),
        ])
    counts, _ = np.histogram(values, bins=[-np.inf, *edges[1:-1], np.inf])
    return counts


def build_training_distribution(data: pd.DataFrame, features: list[str]) -> dict:
    distribution = {}
    for name in features:
        if name not in data or not is_numeric_dtype(data[name]) or is_bool_dtype(data[name]):
            continue
        values = finite_values(data[name])
        if len(values) < 2:
            continue
        edges = np.unique(np.quantile(values, np.linspace(0, 1, 11))).tolist()
        if len(edges) == 2:
            # A two-valued numeric feature still needs a split between its values.
            edges.insert(1, edges[1])
        distribution[name] = {"edges": edges, "counts": bucket_counts(values, edges).tolist()}
    return distribution


def population_stability_index(expected: np.ndarray, actual: np.ndarray) -> float:
    epsilon = 1e-6
    expected_share = (expected / expected.sum() + epsilon) / (1 + epsilon * len(expected))
    actual_share = (actual / actual.sum() + epsilon) / (1 + epsilon * len(actual))
    return float(np.sum((expected_share - actual_share) * np.log(expected_share / actual_share)))
