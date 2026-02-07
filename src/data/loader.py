"""Data loading and preparation for blackbox explanation workflows.

Provides utilities for loading datasets, training simple blackbox models
for demonstration purposes, and preparing reference data for explanation
methods.
"""

import logging
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)


def load_dataset(
    name: str = "adult",
    random_seed: int = 42,
    test_size: float = 0.2,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list, list]:
    """Load a built-in dataset for demonstration.

    Args:
        name: Dataset name. Supported: "adult" (classification),
              "boston" (regression), "iris" (classification).
        random_seed: Random seed for train/test split.
        test_size: Fraction of data reserved for testing.

    Returns:
        Tuple of (X_train, X_test, y_train, y_test, feature_names, feature_types).
    """
    if name == "adult":
        return _load_adult(random_seed, test_size)
    elif name == "boston":
        return _load_boston(random_seed, test_size)
    elif name == "iris":
        return _load_iris_binary(random_seed, test_size)
    else:
        raise ValueError(f"Unknown dataset: {name}. Supported: adult, boston, iris")


def _load_adult(
    random_seed: int, test_size: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list, list]:
    """Load a synthetic version of the Adult Census dataset."""
    from sklearn.datasets import make_classification

    logger.info("Generating synthetic Adult-like classification dataset")
    X, y = make_classification(
        n_samples=1000,
        n_features=10,
        n_informative=6,
        n_redundant=2,
        n_classes=2,
        random_state=random_seed,
    )
    feature_names = [
        "age", "education_num", "capital_gain", "capital_loss",
        "hours_per_week", "work_class", "marital_status",
        "occupation", "relationship", "sex",
    ]
    feature_types = ["continuous"] * 10

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed
    )
    return X_train, X_test, y_train, y_test, feature_names, feature_types


def _load_boston(
    random_seed: int, test_size: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list, list]:
    """Load a synthetic regression dataset similar to Boston Housing."""
    from sklearn.datasets import make_regression

    logger.info("Generating synthetic Boston-like regression dataset")
    X, y = make_regression(
        n_samples=500,
        n_features=8,
        n_informative=5,
        noise=10.0,
        random_state=random_seed,
    )
    feature_names = [
        "rooms", "age", "distance", "tax_rate",
        "pupil_teacher", "lower_status", "median_value", "crime_rate",
    ]
    feature_types = ["continuous"] * 8

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed
    )
    return X_train, X_test, y_train, y_test, feature_names, feature_types


def _load_iris_binary(
    random_seed: int, test_size: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list, list]:
    """Load the Iris dataset as a binary classification problem."""
    from sklearn.datasets import load_iris

    logger.info("Loading Iris dataset (binary: setosa vs non-setosa)")
    data = load_iris()
    X = data.data
    y = (data.target == 0).astype(int)  # setosa vs rest
    feature_names = list(data.feature_names)
    feature_types = ["continuous"] * len(feature_names)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_seed
    )
    return X_train, X_test, y_train, y_test, feature_names, feature_types


def prepare_reference_data(
    X: np.ndarray,
    num_samples: Optional[int] = None,
    random_seed: int = 42,
) -> np.ndarray:
    """Select a subset of data as the reference/background distribution.

    For SHAP, a smaller reference set speeds up computation with minimal
    accuracy loss. For other methods, the full dataset is typically used.

    Args:
        X: Full feature matrix.
        num_samples: Number of reference samples. None uses all data.
        random_seed: Random seed for reproducible sampling.

    Returns:
        Reference data array.
    """
    if num_samples is None or num_samples >= len(X):
        logger.info("Using all %d samples as reference data", len(X))
        return X

    rng = np.random.RandomState(random_seed)
    indices = rng.choice(len(X), size=num_samples, replace=False)
    logger.info(
        "Sampled %d of %d samples as reference data", num_samples, len(X)
    )
    return X[indices]
