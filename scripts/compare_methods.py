#!/usr/bin/env python3
"""
Compare multiple explanation methods side-by-side.

Trains a blackbox model and generates explanations using all four methods,
saving each to a separate HTML file for comparison.

Usage:
    python scripts/compare_methods.py
    python scripts/compare_methods.py --dataset iris --output-dir outputs/comparison
    python scripts/compare_methods.py --help
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data.loader import load_dataset, prepare_reference_data
from src.explainers import (
    create_shap_explainer,
    create_lime_explainer,
    create_pdp_explainer,
    create_morris_explainer,
)
from src.visualization.display import save_explanation

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        choices=["adult", "boston", "iris"],
        default="adult",
        help="Dataset to use (default: adult)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs",
        help="Directory for output HTML files (default: outputs)",
    )
    parser.add_argument(
        "--num-explain",
        type=int,
        default=3,
        help="Number of instances for local explanations (default: 3)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42)",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load data and train model
    logger.info("Loading dataset '%s'", args.dataset)
    X_train, X_test, y_train, y_test, feature_names, feature_types = load_dataset(
        name=args.dataset, random_seed=args.seed
    )

    unique_values = len(set(y_train))
    task = "classification" if unique_values <= 10 else "regression"

    if task == "classification":
        from sklearn.ensemble import RandomForestClassifier

        model = RandomForestClassifier(
            n_estimators=100, max_depth=5, random_state=args.seed
        )
    else:
        from sklearn.ensemble import RandomForestRegressor

        model = RandomForestRegressor(
            n_estimators=100, max_depth=5, random_state=args.seed
        )

    model.fit(X_train, y_train)
    logger.info("Model trained (%s)", task)

    reference_data = prepare_reference_data(X_train, num_samples=100, random_seed=args.seed)
    n_explain = min(args.num_explain, len(X_test))

    # SHAP
    logger.info("Generating SHAP explanations...")
    shap_explainer = create_shap_explainer(model, reference_data, feature_names, feature_types)
    shap_exp = shap_explainer.explain_local(X_test[:n_explain], y_test[:n_explain])
    save_explanation(shap_exp, output_dir / "shap_explanation.html")

    # LIME
    logger.info("Generating LIME explanations...")
    lime_explainer = create_lime_explainer(model, reference_data, feature_names, feature_types)
    lime_exp = lime_explainer.explain_local(X_test[:n_explain], y_test[:n_explain])
    save_explanation(lime_exp, output_dir / "lime_explanation.html")

    # PDP
    logger.info("Generating Partial Dependence explanations...")
    pdp_explainer = create_pdp_explainer(model, reference_data, feature_names, feature_types)
    pdp_exp = pdp_explainer.explain_global()
    save_explanation(pdp_exp, output_dir / "pdp_explanation.html")

    # Morris Sensitivity
    logger.info("Generating Morris Sensitivity explanations...")
    morris_explainer = create_morris_explainer(
        model, reference_data, feature_names, feature_types, N=500
    )
    morris_exp = morris_explainer.explain_global()
    save_explanation(morris_exp, output_dir / "morris_explanation.html")

    logger.info("All explanations saved to %s/", output_dir)
    logger.info("Files: shap_explanation.html, lime_explanation.html, pdp_explanation.html, morris_explanation.html")


if __name__ == "__main__":
    main()
