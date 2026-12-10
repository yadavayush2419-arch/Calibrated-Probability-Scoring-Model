from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.metrics import (
    accuracy_score, roc_auc_score, brier_score_loss, log_loss
)

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True, parents=True)


def expected_calibration_error(y_true, probabilities, n_bins=10):
    """Weighted absolute gap between confidence and observed frequency."""
    y_true = np.asarray(y_true)
    probabilities = np.asarray(probabilities)
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        # Include 1.0 in the final bin.
        if i == n_bins - 1:
            mask = (probabilities >= bin_edges[i]) & (probabilities <= bin_edges[i + 1])
        else:
            mask = (probabilities >= bin_edges[i]) & (probabilities < bin_edges[i + 1])
        if np.any(mask):
            avg_confidence = probabilities[mask].mean()
            observed_rate = y_true[mask].mean()
            ece += mask.mean() * abs(avg_confidence - observed_rate)
    return float(ece)


def main():
    data = load_breast_cancer()
    X = data.data
    # scikit-learn encodes malignant as 0; convert it to positive class 1.
    y = (data.target == 0).astype(int)

    # Hold out a final test set. Calibration is learned using training data only.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, random_state=42)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ),
    }

    probability_sets = {}
    rows = []

    for name, model in models.items():
        model.fit(X_train, y_train)
        raw_prob = model.predict_proba(X_test)[:, 1]

        # Isotonic is flexible; sigmoid (Platt scaling) is a robust alternative.
        calibrated = CalibratedClassifierCV(
            estimator=model, method="sigmoid", cv=5
        )
        calibrated.fit(X_train, y_train)
        calibrated_prob = calibrated.predict_proba(X_test)[:, 1]

        probability_sets[name] = {
            "Uncalibrated": raw_prob,
            "Sigmoid calibrated": calibrated_prob,
        }

        for label, prob in probability_sets[name].items():
            rows.append({
                "Model": name,
                "Probability type": label,
                "Accuracy (0.5 threshold)": accuracy_score(y_test, prob >= 0.5),
                "ROC AUC": roc_auc_score(y_test, prob),
                "Brier score (lower is better)": brier_score_loss(y_test, prob),
                "Log loss (lower is better)": log_loss(y_test, prob),
                "ECE (lower is better)": expected_calibration_error(y_test, prob),
            })

    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT / "metrics.csv", index=False)
    print("\nTEST-SET RESULTS")
    print(results.round(4).to_string(index=False))

    # Reliability diagrams: compare raw and calibrated scores for each model.
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True, sharey=True)
    for ax, (name, probs) in zip(axes, probability_sets.items()):
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        for label, prob in probs.items():
            CalibrationDisplay.from_predictions(
                y_test, prob, n_bins=10, strategy="uniform",
                name=label, ax=ax
            )
        ax.set_title(name)
        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed positive frequency")
        ax.legend()
        ax.grid(alpha=0.25)
    fig.suptitle("Reliability diagrams: uncalibrated vs calibrated")
    fig.tight_layout()
    fig.savefig(OUTPUT / "reliability_diagrams.png", dpi=160)
    plt.close(fig)

    # Distribution of predicted probabilities makes the calibration change visible.
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for row_index, (name, probs) in enumerate(probability_sets.items()):
        for col_index, (label, prob) in enumerate(probs.items()):
            ax = axes[row_index, col_index]
            ax.hist(prob, bins=15, range=(0, 1), edgecolor="black")
            ax.set_title(f"{name}\n{label}")
            ax.set_xlabel("Predicted probability of malignant class")
            ax.set_ylabel("Number of test examples")
            ax.grid(axis="y", alpha=0.2)
    fig.suptitle("Predicted probability distributions")
    fig.tight_layout()
    fig.savefig(OUTPUT / "probability_comparison.png", dpi=160)
    plt.close(fig)

    # Store enough information to reproduce the short report.
    summary = {
        "dataset": "scikit-learn Wisconsin Diagnostic Breast Cancer dataset",
        "positive_class": "malignant (target=1)",
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "random_state": 42,
        "calibration": "sigmoid (Platt scaling), 5-fold CV on training data",
        "metrics": rows,
    }
    (OUTPUT / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nSaved metrics and plots in: {OUTPUT}")


if __name__ == "__main__":
    main()
