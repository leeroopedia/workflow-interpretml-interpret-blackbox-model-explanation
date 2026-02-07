# Blackbox Model Explanation with InterpretML

> Explain any machine learning model's predictions using SHAP, LIME, Partial Dependence, and Morris Sensitivity Analysis through a unified interface.

## Overview

### What is this?

This workflow lets you understand *why* a machine learning model makes specific predictions, even when the model itself is a "black box" (like a random forest, gradient boosting machine, or neural network). It wraps four well-established explanation techniques behind InterpretML's unified API, so you get consistent output regardless of which method you choose.

### Why use this?

Machine learning models often achieve high accuracy but offer no insight into their reasoning. This is a problem when you need to debug model behavior, satisfy regulatory requirements (e.g., GDPR right to explanation), audit for fairness, or simply build trust with stakeholders. Without explanation tools, you would need to implement each method's library independently and handle different output formats. This workflow standardizes everything into a single interface with consistent visualization.

### When to use this?

Use this workflow when you have a trained model and need to understand its predictions. The model can be any callable that accepts feature data and returns predictions.

**Example use cases:**
- Debugging why a credit risk model rejects specific applicants
- Auditing a hiring algorithm for fairness across demographic groups
- Understanding which sensor readings drive anomaly detection alerts
- Comparing feature importance across different explanation methods

---

## Quick Start

### Prerequisites

- Python 3.10+
- A trained scikit-learn compatible model (or any model with a `predict`/`predict_proba` method)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-interpretml-interpret-blackbox-model-explanation.git
cd workflow-interpretml-interpret-blackbox-model-explanation
pip install -r requirements.txt
```

### Basic Usage

```bash
# Explain a demo model using SHAP (default)
python scripts/explain.py --method shap

# Explain using LIME
python scripts/explain.py --method lime --dataset iris

# Generate Partial Dependence plots
python scripts/explain.py --method pdp --save-html outputs/pdp.html

# Run Morris Sensitivity Analysis
python scripts/explain.py --method morris --save-html outputs/morris.html

# Compare all methods side-by-side
python scripts/compare_methods.py --output-dir outputs/comparison
```

---

## Project Structure

```
workflow-interpretml-interpret-blackbox-model-explanation/
├── README.md
├── requirements.txt
├── config/
│   └── default.yaml              # Default configuration parameters
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── loader.py             # Dataset loading and reference data preparation
│   ├── explainers/
│   │   ├── __init__.py
│   │   ├── shap_explainer.py     # SHAP KernelExplainer wrapper
│   │   ├── lime_explainer.py     # LIME TabularExplainer wrapper
│   │   ├── pdp_explainer.py      # Partial Dependence wrapper
│   │   └── morris_explainer.py   # Morris Sensitivity wrapper
│   └── visualization/
│       ├── __init__.py
│       └── display.py            # Show and save explanation visualizations
├── scripts/
│   ├── explain.py                # Main entry point for single-method explanation
│   └── compare_methods.py        # Run all four methods and save comparison
├── tests/
│   ├── __init__.py
│   ├── test_explainers.py        # Tests for all four explainer wrappers
│   └── test_data_loader.py       # Tests for data loading utilities
└── .gitignore
```

**Why this structure?** The workflow separates concerns by responsibility: `src/explainers/` contains one module per explanation method, `src/data/` handles data preparation, and `src/visualization/` manages output rendering. This mirrors how practitioners think about the workflow (prepare data → choose method → explain → visualize) and makes it straightforward to add new explanation methods.

---

## Configuration

The `config/default.yaml` file controls all configurable parameters. You can also override settings via command-line arguments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `method` | Explanation method: `shap`, `lime`, `pdp`, or `morris` | `shap` |
| `shap.nsamples` | KernelSHAP approximation samples | `"auto"` |
| `lime.num_samples` | Perturbation samples per instance | `5000` |
| `lime.num_features` | Top features in explanation | `10` |
| `pdp.num_points` | Grid points per feature | `10` |
| `pdp.std_coef` | Standard deviation band width | `1.0` |
| `morris.N` | Number of Morris trajectories | `1000` |
| `morris.num_levels` | Sampling grid levels | `4` |
| `data.num_background_samples` | Reference samples (null = all) | `null` |
| `data.random_seed` | Reproducibility seed | `42` |

---

## Detailed Usage

### Step-by-Step Guide

The workflow follows four steps that map directly to the InterpretML blackbox explanation pipeline:

#### Step 1: Prepare Model and Reference Data

The model must expose a prediction function (`predict_proba` for classification, `predict` for regression). The reference data serves as the background distribution for SHAP, the feature statistics for LIME, and the marginalization set for PDP.

```python
from src.data.loader import load_dataset, prepare_reference_data
from sklearn.ensemble import RandomForestClassifier

X_train, X_test, y_train, y_test, feature_names, feature_types = load_dataset("adult")
model = RandomForestClassifier(n_estimators=100).fit(X_train, y_train)
reference_data = prepare_reference_data(X_train, num_samples=100)
```

#### Step 2: Select and Initialize Explainer

Choose based on your goal:
- **SHAP**: Theoretically grounded local attributions (Shapley values). Computationally expensive.
- **LIME**: Fast local approximations via weighted linear surrogates. Results may vary between runs.
- **PDP**: Global marginal feature effects. Shows average prediction as a feature varies.
- **Morris**: Efficient global sensitivity screening. Identifies influential features quickly.

```python
from src.explainers import create_shap_explainer
explainer = create_shap_explainer(model, reference_data, feature_names, feature_types)
```

#### Step 3: Generate Explanations

```python
# Local explanations (SHAP, LIME)
explanation = explainer.explain_local(X_test[:5], y_test[:5])

# Global explanations (PDP, Morris)
explanation = explainer.explain_global()
```

#### Step 4: Visualize

```python
from src.visualization.display import show_explanation, save_explanation

# Interactive display (Jupyter or browser)
show_explanation(explanation)

# Save to HTML file
save_explanation(explanation, "outputs/shap_explanation.html")
```

### Advanced Options

```bash
# Use fewer background samples for faster SHAP computation
python scripts/explain.py --method shap --num-background 50

# Explain more instances
python scripts/explain.py --method lime --num-explain 20

# Fine-tune PDP resolution
python scripts/explain.py --method pdp --pdp-points 20

# Fewer Morris trajectories for quicker screening
python scripts/explain.py --method morris --morris-n 200 --morris-levels 6

# Load configuration from file
python scripts/explain.py --config config/default.yaml
```

### Method Selection Guide

| Method | Scope | Speed | Consistency | Best For |
|--------|-------|-------|-------------|----------|
| SHAP | Local | Slow | High (Shapley axioms) | Precise per-instance attribution |
| LIME | Local | Fast | Moderate (stochastic) | Quick local approximations |
| PDP | Global | Moderate | High (deterministic) | Understanding marginal effects |
| Morris | Global | Fast | Moderate (sampling) | Feature importance screening |

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

This project follows standard Python conventions with type hints on all public function signatures. Use `ruff` or `flake8` for linting:

```bash
pip install ruff
ruff check src/ scripts/ tests/
```

---

## References

- [InterpretML Repository](https://github.com/interpretml/interpret)
- [InterpretML Documentation](https://interpret.ml/docs)
- [SHAP Paper](https://papers.nips.cc/paper/7062-a-unified-approach-to-interpreting-model-predictions.pdf) - Lundberg & Lee, NeurIPS 2017
- [LIME Paper](https://arxiv.org/pdf/1602.04938.pdf) - Ribeiro, Singh & Guestrin, KDD 2016
- [Partial Dependence](https://projecteuclid.org/euclid.aos/1013203451) - Friedman, Annals of Statistics 2001
- [Morris Method](https://doi.org/10.1080/00401706.1991.10484804) - Morris, Technometrics 1991

---

## License

MIT License
