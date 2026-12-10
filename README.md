# Calibrated Probability Scoring Model

A reproducible machine-learning project comparing **Logistic Regression** and **Random Forest**, then improving probability estimates with **sigmoid calibration (Platt scaling)**.

## Project contents

```text
calibrated_probability_scoring_model/
├── src/
│   └── train_calibration.py
├── outputs/                 # Created when the script runs
├── requirements.txt
├── REPORT.md
└── README.md
```

## Dataset

The project uses the Wisconsin Diagnostic Breast Cancer dataset bundled with scikit-learn, so no external download is required. The positive class is `malignant` (explicitly mapped to `1`; scikit-learn's original encoding uses `0` for malignant). This is an educational demonstration, **not a clinical diagnostic tool**.

## Setup and run (Windows PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/train_calibration.py
```

On macOS/Linux, activate with `source .venv/bin/activate`.

## What the script does

1. Makes a stratified train/test split.
2. Trains Logistic Regression and Random Forest.
3. Produces raw positive-class probabilities with `predict_proba()`.
4. Fits sigmoid-calibrated versions using 5-fold cross-validation on training data only.
5. Evaluates raw and calibrated probabilities on the untouched test set.
6. Saves `metrics.csv`, `reliability_diagrams.png`, `probability_comparison.png`, and `run_summary.json` in `outputs/`.

## Evaluation

- **ROC AUC:** ranking/discrimination; higher is better.
- **Brier score:** mean squared probability error; lower is better.
- **Log loss:** penalizes confident wrong predictions; lower is better.
- **ECE:** weighted average absolute difference between predicted confidence and observed positive frequency across 10 probability bins; lower is better.
- **Accuracy:** threshold-based classification accuracy at 0.5. It is included for context, but calibration is about probability quality, not only hard-label accuracy.

## Calibration interpretation

A reliability diagram compares the average predicted probability in each bin with the actual fraction of positive examples in that bin. A well-calibrated model lies near the diagonal. Calibration may improve Brier score, log loss, and ECE, but it is not guaranteed to improve every metric or ranking performance on every dataset.

## Good practice

Keep calibration data separate from final test data. This project uses cross-validation within the training partition for calibration and evaluates once on the held-out test partition. For production use, monitor calibration over time and recalibrate when the data distribution changes.
