#!/usr/bin/env python3
"""
Explain a blackbox model using SHAP, LIME, Partial Dependence, or Morris Sensitivity.

This is the main entry point for the Blackbox Model Explanation workflow.
It trains a simple blackbox model on a built-in dataset, then generates
explanations using the selected method.

Usage:
    python scripts/explain.py --method shap
    python scripts/explain.py --method lime --dataset iris
    python scripts/explain.py --method pdp --save-html outputs/pdp.html
    python scripts/explain.py --method morris --morris-n 500
    python scripts/explain.py --config config/default.yaml
    python scripts/explain.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_dataset, prepare_reference_data
from src.explainers import (
    create_shap_explainer,
    create_lime_explainer,
    create_pdp_explainer,
    create_morris_explainer,
)
from src.visualization.display import show_explanation, save_explanation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from a YAML file."""
    try:
        import yaml
    except ImportError:
        logger.warning("PyYAML not installed; ignoring config file")
        return {}

    with open(config_path) as f:
        return yaml.safe_load(f) or {}


def train_blackbox_model(X_train, y_train, task: str = "classification"):
    """Train a simple blackbox model for demonstration.

    Args:
        X_train: Training features.
        y_train: Training targets.
        task: "classification" or "regression".

    Returns:
        Fitted scikit-learn model.
    """
    if task == "classification":
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(
            n_estimators=100, max_depth=5, random_state=42
        )
    else:
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(
            n_estimators=100, max_depth=5, random_state=42
        )

    logger.info("Training %s model on %d samples", task, len(X_train))
    model.fit(X_train, y_train)
    logger.info("Model trained successfully")
    return model


def run_explanation(args):
    """Run the full explanation workflow."""

    # Step 1: Load data
    logger.info("Step 1: Loading dataset '%s'", args.dataset)
    X_train, X_test, y_train, y_test, feature_names, feature_types = load_dataset(
        name=args.dataset, random_seed=args.seed
    )

    # Determine task type from dataset
    unique_values = len(set(y_train))
    task = "classification" if unique_values <= 10 else "regression"
    logger.info("Detected task type: %s (%d unique target values)", task, unique_values)

    # Train blackbox model
    model = train_blackbox_model(X_train, y_train, task)

    # Prepare reference data
    reference_data = prepare_reference_data(
        X_train, num_samples=args.num_background, random_seed=args.seed
    )

    # Step 2: Select and create explainer
    method = args.method
    logger.info("Step 2: Creating %s explainer", method.upper())

    if method == "shap":
        explainer = create_shap_explainer(
            model, reference_data, feature_names, feature_types
        )
    elif method == "lime":
        explainer = create_lime_explainer(
            model, reference_data, feature_names, feature_types
        )
    elif method == "pdp":
        explainer = create_pdp_explainer(
            model,
            reference_data,
            feature_names,
            feature_types,
            num_points=args.pdp_points,
        )
    elif method == "morris":
        explainer = create_morris_explainer(
            model,
            reference_data,
            feature_names,
            feature_types,
            N=args.morris_n,
            num_levels=args.morris_levels,
        )
    else:
        logger.error("Unknown method: %s", method)
        sys.exit(1)

    # Step 3: Generate explanations
    logger.info("Step 3: Generating explanations")
    if method in ("shap", "lime"):
        n_explain = min(args.num_explain, len(X_test))
        explanation = explainer.explain_local(
            X_test[:n_explain], y_test[:n_explain]
        )
        logger.info(
            "Generated local explanations for %d instances", n_explain
        )
    else:
        explanation = explainer.explain_global()
        logger.info("Generated global explanation")

    # Step 4: Visualize or save
    logger.info("Step 4: Handling output")
    if args.save_html:
        output_path = save_explanation(explanation, args.save_html)
        logger.info("Explanation saved to %s", output_path)
    else:
        logger.info("Displaying explanation (use --save-html to save instead)")
        show_explanation(explanation)

    logger.info("Workflow completed successfully")
    return explanation


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--method",
        choices=["shap", "lime", "pdp", "morris"],
        default="shap",
        help="Explanation method (default: shap)",
    )
    parser.add_argument(
        "--dataset",
        choices=["adult", "boston", "iris"],
        default="adult",
        help="Built-in dataset to use (default: adult)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file",
    )
    parser.add_argument(
        "--num-explain",
        type=int,
        default=5,
        help="Number of instances to explain for local methods (default: 5)",
    )
    parser.add_argument(
        "--num-background",
        type=int,
        default=None,
        help="Number of background/reference samples (default: all)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    parser.add_argument(
        "--save-html",
        type=str,
        default=None,
        help="Save explanation to HTML file instead of displaying",
    )
    parser.add_argument(
        "--pdp-points",
        type=int,
        default=10,
        help="Number of PDP grid points (default: 10)",
    )
    parser.add_argument(
        "--morris-n",
        type=int,
        default=1000,
        help="Number of Morris trajectories (default: 1000)",
    )
    parser.add_argument(
        "--morris-levels",
        type=int,
        default=4,
        help="Number of Morris grid levels (default: 4)",
    )

    args = parser.parse_args()

    # Override args from config if provided
    if args.config:
        config = load_config(args.config)
        if config.get("method"):
            args.method = config["method"]
        data_cfg = config.get("data", {})
        if data_cfg.get("num_background_samples"):
            args.num_background = data_cfg["num_background_samples"]
        if data_cfg.get("random_seed"):
            args.seed = data_cfg["random_seed"]

    run_explanation(args)


if __name__ == "__main__":
    main()
