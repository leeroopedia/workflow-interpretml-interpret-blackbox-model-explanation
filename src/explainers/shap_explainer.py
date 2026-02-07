"""SHAP KernelExplainer wrapper using InterpretML's unified API.

Computes Shapley values for any blackbox model via kernel approximation.
Shapley values decompose a prediction into additive feature contributions
that sum to the difference between the prediction and the expected value.

Reference:
    Lundberg, S.M. and Lee, S.I., 2017. "A unified approach to interpreting
    model predictions." NeurIPS.
"""

import logging
from typing import Any, Callable, List, Optional, Union

import numpy as np
from interpret.blackbox import ShapKernel

logger = logging.getLogger(__name__)


def create_shap_explainer(
    model: Union[Any, Callable],
    data: np.ndarray,
    feature_names: Optional[List[str]] = None,
    feature_types: Optional[List[str]] = None,
    **kwargs,
) -> ShapKernel:
    """Create a SHAP KernelExplainer for a blackbox model.

    The model must expose a prediction function: predict_proba for
    classification or predict for regression. The reference data defines
    the baseline expectation against which feature attributions are computed.

    Args:
        model: Trained model or prediction function.
        data: Reference/background data for computing SHAP expected values.
        feature_names: Optional list of feature names.
        feature_types: Optional list of feature types.
        **kwargs: Additional arguments passed to shap.KernelExplainer.

    Returns:
        Initialized ShapKernel explainer.

    Raises:
        Exception: If the model is multiclass (not supported).

    Example:
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> explainer = create_shap_explainer(model, X_train)
        >>> explanation = explainer.explain_local(X_test[:5])
    """
    logger.info(
        "Creating SHAP KernelExplainer with %d reference samples", len(data)
    )
    explainer = ShapKernel(
        model=model,
        data=data,
        feature_names=feature_names,
        feature_types=feature_types,
        **kwargs,
    )
    logger.info("SHAP explainer initialized successfully")
    return explainer
