"""Tests for the data loading module."""

import numpy as np
import pytest

from src.data.loader import load_dataset, prepare_reference_data


class TestLoadDataset:
    def test_load_adult(self):
        X_train, X_test, y_train, y_test, names, types = load_dataset("adult")
        assert X_train.shape[1] == 10
        assert len(names) == 10
        assert len(types) == 10
        assert len(y_train) == len(X_train)

    def test_load_boston(self):
        X_train, X_test, y_train, y_test, names, types = load_dataset("boston")
        assert X_train.shape[1] == 8
        assert len(names) == 8

    def test_load_iris(self):
        X_train, X_test, y_train, y_test, names, types = load_dataset("iris")
        assert X_train.shape[1] == 4
        assert set(y_train).issubset({0, 1})

    def test_unknown_dataset(self):
        with pytest.raises(ValueError, match="Unknown dataset"):
            load_dataset("nonexistent")


class TestPrepareReferenceData:
    def test_full_data(self):
        X = np.random.randn(100, 5)
        ref = prepare_reference_data(X)
        assert len(ref) == 100

    def test_subsample(self):
        X = np.random.randn(100, 5)
        ref = prepare_reference_data(X, num_samples=30)
        assert len(ref) == 30

    def test_subsample_larger_than_data(self):
        X = np.random.randn(50, 5)
        ref = prepare_reference_data(X, num_samples=100)
        assert len(ref) == 50
