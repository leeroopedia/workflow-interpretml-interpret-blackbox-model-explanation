"""Partial Dependence Plot explainer using InterpretML's unified API.

Computes the marginal effect of individual features on predictions by
averaging the model output over the reference data while varying one
feature at a time across its range.

Reference:
    Friedman, J.H., 2001. "Greedy function approximation: a gradient
    boosting machine." Annals of statistics.
"""

import logging
from typing import Any, Callable, List, Optional, Union

import numpy as np
from interpret.blackbox import PartialDependence

logger = logging.getLogger(__name__)


def create_pdp_explainer(
    model: Union[Any, Callable],
    data: np.ndarray,
    feature_names: Optional[List[str]] = None,
    feature_types: Optional[List[str]] = None,
    num_points: int = 10,
    std_coef: float = 1.0,
) -> PartialDependence:
    """Create a Partial Dependence explainer for a blackbox model.

    PDP computes the average prediction across the reference data for
    each value in a feature's grid, revealing the marginal relationship
    between features and predictions.

    Args:
        model: Trained model or prediction function.
        data: Reference data over which to marginalize.
        feature_names: Optional list of feature names.
        feature_types: Optional list of feature types.
        num_points: Number of grid points along each feature axis.
        std_coef: Standard deviation coefficient for confidence bands.

    Returns:
        Initialized PartialDependence explainer with pre-computed PDP data.

    Example:
        >>> explainer = create_pdp_explainer(model, X_train)
        >>> explanation = explainer.explain_global()
    """
    logger.info(
        "Creating Partial Dependence explainer with %d samples, %d grid points",
        len(data),
        num_points,
    )
    explainer = PartialDependence(
        model=model,
        data=data,
        feature_names=feature_names,
        feature_types=feature_types,
        num_points=num_points,
        std_coef=std_coef,
    )
    logger.info("Partial Dependence explainer initialized successfully")
    return explainer
