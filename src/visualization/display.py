"""Visualization and persistence for explanation objects.

Wraps InterpretML's show() and preserve() functions for displaying
interactive explanations and saving them to HTML files.
"""

import logging
from pathlib import Path
from typing import Optional, Union

logger = logging.getLogger(__name__)


def show_explanation(
    explanation,
    key: int = -1,
    **kwargs,
) -> None:
    """Display an interactive visualization of an explanation.

    Renders the explanation using InterpretML's auto-detected provider:
    inline for Jupyter notebooks, or a Dash server for scripts.

    Args:
        explanation: An Explanation object from any explainer's
            explain_local() or explain_global() method.
        key: Index of the specific explanation entry to show.
            Use -1 for the overall summary view.
        **kwargs: Additional arguments passed to the visualization provider.
    """
    from interpret import show

    logger.info("Displaying explanation (key=%s)", key)
    show(explanation, key=key, **kwargs)


def save_explanation(
    explanation,
    output_path: Union[str, Path],
    selector_key: Optional[Union[int, str]] = None,
) -> Path:
    """Save an explanation visualization to an HTML file.

    For Plotly figures, saves as interactive HTML. For DataFrames, saves
    as an HTML table. For HTML strings, saves directly.

    Args:
        explanation: An Explanation object.
        output_path: File path for the saved HTML.
        selector_key: Specific explanation entry to save.
            If int, used as index. If str, looked up in the selector.

    Returns:
        Path to the saved file.
    """
    from interpret import preserve

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Saving explanation to %s", output_path)
    preserve(explanation, selector_key=selector_key, file_name=str(output_path))
    logger.info("Explanation saved successfully")
    return output_path
