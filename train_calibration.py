"""Train classifiers and compare uncalibrated, Platt, and isotonic probabilities."""

from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)
RANDOM_STATE = 42
N_BINS = 10


def expected_calibration_error(y_true, probabilities, n_bins=N_BINS):
    """Calculate weighted ECE using equal-width probability bins."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0

    for bin_index in range(n_bins):
        lower, upper = bin_edges[bin_index], bin_edges[bin_index + 1]
        if bin_index == n_bins - 1:
            in_bin = (probabilities >= lower) & (probabilities <= upper)
        else:
            in_bin = (probabilities >= lower) & (probabilities < upper)

        if in_bin.any():
            confidence = probabilities[in_bin].mean()
            observed_frequency = y_true[in_bin].mean()
            ece += in_bin.mean() * abs(confidence - observed_frequency)

    return float(ece)


def evaluate_probabilities(y_true, probabilities):
    """Return classification and probability-quality metrics."""
    predicted_labels = (probabilities >= 0.5).astype(int)
    return {
        "Accuracy (threshold=0.5)": accuracy_score(y_true, predicted_labels),
        "ROC AUC": roc_auc_score(y_true, probabilities),
        "Brier Score": brier_score_loss(y_true, probabilities),
        "Log Loss": log_loss(y_true, probabilities, labels=[0, 1]),
        "ECE (10 bins)": expected_calibration_error(y_true, probabilities),
    }


def make_reliability_plot(y_true, probability_results):
    """Save reliability diagrams for every model and calibration method."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9), sharex=True, sharey=True)
    methods = ["Uncalibrated", "Platt Scaling", "Isotonic Regression"]

    for row_index, model_name in enumerate(probability_results):
        for col_index, method in enumerate(methods):
            ax = axes[row_index, col_index]
            probabilities = probability_results[model_name][method]
            CalibrationDisplay.from_predictions(
                y_true,
                probabilities,
                n_bins=N_BINS,
                strategy="uniform",
                name=method,
                ax=ax,
            )
            ax.set_title(f"{model_name}\n{method}")
            ax.set_xlabel("Mean predicted probability")
            ax.set_ylabel("Observed positive frequency")
            ax.grid(alpha=0.25)

    fig.suptitle("Reliability diagrams: original vs calibrated probabilities", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "reliability_diagrams.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_probability_plot(probability_results):
    """Save histograms showing the predicted probability distributions."""
    methods = ["Uncalibrated", "Platt Scaling", "Isotonic Regression"]
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))

    for row_index, model_name in enumerate(probability_results):
        for col_index, method in enumerate(methods):
            ax = axes[row_index, col_index]
            ax.hist(
                probability_results[model_name][method],
                bins=15,
                range=(0, 1),
                edgecolor="black",
            )
            ax.set_title(f"{model_name}\n{method}")
            ax.set_xlabel("Predicted probability of malignancy")
            ax.set_ylabel("Number of test examples")
            ax.grid(axis="y", alpha=0.2)

    fig.suptitle("Predicted probability distributions", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "probability_comparison.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    # Convert the original scikit-learn target to: malignant=1, benign=0.
    dataset = load_breast_cancer()
    features = dataset.data
    target = (dataset.target == 0).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    base_models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    probability_results = {}
    metric_rows = []

    for model_name, base_model in base_models.items():
        # Fit the ordinary model for its uncalibrated test probabilities.
        base_model.fit(X_train, y_train)
        raw_probabilities = base_model.predict_proba(X_test)[:, 1]

        probability_results[model_name] = {
            "Uncalibrated": raw_probabilities,
        }

        # Calibration is fitted only on the training partition.
        for method_name, method in [
            ("Platt Scaling", "sigmoid"),
            ("Isotonic Regression", "isotonic"),
        ]:
            calibrated_model = CalibratedClassifierCV(
                estimator=base_model,
                method=method,
                cv=5,
            )
            calibrated_model.fit(X_train, y_train)
            calibrated_probabilities = calibrated_model.predict_proba(X_test)[:, 1]
            probability_results[model_name][method_name] = calibrated_probabilities

        for probability_type, probabilities in probability_results[model_name].items():
            row = {
                "Model": model_name,
                "Probability Type": probability_type,
            }
            row.update(evaluate_probabilities(y_test, probabilities))
            metric_rows.append(row)

    metrics = pd.DataFrame(metric_rows)
    metrics.to_csv(OUTPUT_DIR / "metrics.csv", index=False)

    make_reliability_plot(y_test, probability_results)
    make_probability_plot(probability_results)

    run_summary = {
        "dataset": "Wisconsin Diagnostic Breast Cancer (scikit-learn)",
        "positive_class": "malignant (1)",
        "negative_class": "benign (0)",
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "random_state": RANDOM_STATE,
        "test_size": 0.25,
        "calibration_methods": ["sigmoid (Platt Scaling)", "isotonic regression"],
        "cross_validation_folds": 5,
        "ece_bins": N_BINS,
        "metrics": metric_rows,
        "note": "Educational demonstration only; not a clinical diagnostic system.",
    }
    (OUTPUT_DIR / "run_summary.json").write_text(
        json.dumps(run_summary, indent=2),
        encoding="utf-8",
    )

    print("\nTEST SET METRICS")
    print(metrics.round(4).to_string(index=False))
    print(f"\nAll output files saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
