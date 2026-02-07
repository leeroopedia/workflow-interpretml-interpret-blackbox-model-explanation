"""Morris Sensitivity Analysis explainer using InterpretML's unified API.

Implements the Method of Morris (Elementary Effects) for efficiently
screening which input features have the largest influence on model output.
Uses a one-at-a-time (OAT) design to compute mean absolute elementary
effects (mu*) and their standard deviations (sigma).

Reference:
    Morris, M.D., 1991. "Factorial sampling plans for preliminary
    computational experiments." Technometrics.
"""

import logging
from typing import Any, Callable, List, Optional, Union

import numpy as np
from interpret.blackbox import MorrisSensitivity

logger = logging.getLogger(__name__)


def create_morris_explainer(
    model: Union[Any, Callable],
    data: np.ndarray,
    feature_names: Optional[List[str]] = None,
    feature_types: Optional[List[str]] = None,
    N: int = 1000,
    num_levels: int = 4,
    **kwargs,
) -> MorrisSensitivity:
    """Create a Morris Sensitivity explainer for a blackbox model.

    Morris analysis generates random trajectories through the feature space,
    perturbing one feature at a time, to compute sensitivity indices.
    Features with high mu* values have strong effects on the output.
    Features with high sigma values have nonlinear or interaction effects.

    Args:
        model: Trained model or prediction function.
        data: Reference data defining feature bounds.
        feature_names: Optional list of feature names.
        feature_types: Optional list of feature types.
        N: Number of trajectories for Morris sampling.
        num_levels: Number of grid levels for the sampling design.
        **kwargs: Additional arguments passed to SALib.analyze.morris.analyze.

    Returns:
        Initialized MorrisSensitivity explainer with pre-computed indices.

    Example:
        >>> explainer = create_morris_explainer(model, X_train)
        >>> explanation = explainer.explain_global()
    """
    logger.info(
        "Creating Morris Sensitivity explainer with %d samples, N=%d, num_levels=%d",
        len(data),
        N,
        num_levels,
    )

    from interpret.blackbox._sensitivity import MorrisSampler

    sampler = MorrisSampler(N=N, num_levels=num_levels)

    explainer = MorrisSensitivity(
        model=model,
        data=data,
        feature_names=feature_names,
        feature_types=feature_types,
        sampler=sampler,
        **kwargs,
    )
    logger.info("Morris Sensitivity explainer initialized successfully")
    return explainer
