"""Tests for blackbox explainer factory functions."""

import numpy as np
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


@pytest.fixture
def classification_data():
    X, y = make_classification(
        n_samples=200, n_features=5, n_informative=3, random_state=42
    )
    model = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=42)
    model.fit(X[:160], y[:160])
    feature_names = [f"feature_{i}" for i in range(5)]
    return model, X[:160], X[160:], y[:160], y[160:], feature_names


@pytest.fixture
def regression_data():
    X, y = make_regression(
        n_samples=200, n_features=5, n_informative=3, noise=5.0, random_state=42
    )
    model = RandomForestRegressor(n_estimators=10, max_depth=3, random_state=42)
    model.fit(X[:160], y[:160])
    feature_names = [f"feature_{i}" for i in range(5)]
    return model, X[:160], X[160:], y[:160], y[160:], feature_names


class TestSHAPExplainer:
    def test_shap_classification(self, classification_data):
        from src.explainers.shap_explainer import create_shap_explainer

        model, X_train, X_test, _, y_test, feature_names = classification_data
        explainer = create_shap_explainer(model, X_train[:50], feature_names)
        explanation = explainer.explain_local(X_test[:2], y_test[:2])
        assert explanation is not None

    def test_shap_regression(self, regression_data):
        from src.explainers.shap_explainer import create_shap_explainer

        model, X_train, X_test, _, y_test, feature_names = regression_data
        explainer = create_shap_explainer(model, X_train[:50], feature_names)
        explanation = explainer.explain_local(X_test[:2], y_test[:2])
        assert explanation is not None


class TestLIMEExplainer:
    def test_lime_classification(self, classification_data):
        from src.explainers.lime_explainer import create_lime_explainer

        model, X_train, X_test, _, y_test, feature_names = classification_data
        explainer = create_lime_explainer(model, X_train[:50], feature_names)
        explanation = explainer.explain_local(X_test[:2], y_test[:2])
        assert explanation is not None

    def test_lime_regression(self, regression_data):
        from src.explainers.lime_explainer import create_lime_explainer

        model, X_train, X_test, _, y_test, feature_names = regression_data
        explainer = create_lime_explainer(model, X_train[:50], feature_names)
        explanation = explainer.explain_local(X_test[:2], y_test[:2])
        assert explanation is not None


class TestPDPExplainer:
    def test_pdp_classification(self, classification_data):
        from src.explainers.pdp_explainer import create_pdp_explainer

        model, X_train, _, _, _, feature_names = classification_data
        explainer = create_pdp_explainer(
            model, X_train[:50], feature_names, num_points=5
        )
        explanation = explainer.explain_global()
        assert explanation is not None

    def test_pdp_regression(self, regression_data):
        from src.explainers.pdp_explainer import create_pdp_explainer

        model, X_train, _, _, _, feature_names = regression_data
        explainer = create_pdp_explainer(
            model, X_train[:50], feature_names, num_points=5
        )
        explanation = explainer.explain_global()
        assert explanation is not None


class TestMorrisExplainer:
    def test_morris_classification(self, classification_data):
        from src.explainers.morris_explainer import create_morris_explainer

        model, X_train, _, _, _, feature_names = classification_data
        explainer = create_morris_explainer(
            model, X_train[:50], feature_names, N=100, num_levels=4
        )
        explanation = explainer.explain_global()
        assert explanation is not None

    def test_morris_regression(self, regression_data):
        from src.explainers.morris_explainer import create_morris_explainer

        model, X_train, _, _, _, feature_names = regression_data
        explainer = create_morris_explainer(
            model, X_train[:50], feature_names, N=100, num_levels=4
        )
        explanation = explainer.explain_global()
        assert explanation is not None
