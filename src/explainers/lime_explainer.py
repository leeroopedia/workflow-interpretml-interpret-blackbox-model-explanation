"""LIME explainer wrapper using InterpretML's unified API.

Generates local explanations by fitting weighted linear surrogate models
around each instance to approximate the blackbox model's behavior locally.

Reference:
    Ribeiro, M.T., Singh, S. and Guestrin, C., 2016. "Why should I trust
    you? Explaining the predictions of any classifier." KDD.
"""

import logging
from typing import Any, Callable, List, Optional, Union

import numpy as np
from interpret.blackbox import LimeTabular

logger = logging.getLogger(__name__)


def create_lime_explainer(
    model: Union[Any, Callable],
    data: np.ndarray,
    feature_names: Optional[List[str]] = None,
    feature_types: Optional[List[str]] = None,
    **kwargs,
) -> LimeTabular:
    """Create a LIME explainer for a blackbox model.

    LIME generates local surrogate explanations by perturbing instances,
    getting model predictions, and fitting a weighted sparse linear model.

    Args:
        model: Trained model or prediction function.
        data: Reference data for initializing LIME's feature statistics.
        feature_names: Optional list of feature names.
        feature_types: Optional list of feature types.
        **kwargs: Additional arguments passed to LimeTabularExplainer.

    Returns:
        Initialized LimeTabular explainer.

    Example:
        >>> explainer = create_lime_explainer(model, X_train)
        >>> explanation = explainer.explain_local(X_test[:5])
    """
    logger.info(
        "Creating LIME explainer with %d reference samples", len(data)
    )
    explainer = LimeTabular(
        model=model,
        data=data,
        feature_names=feature_names,
        feature_types=feature_types,
        **kwargs,
    )
    logger.info("LIME explainer initialized successfully")
    return explainer
