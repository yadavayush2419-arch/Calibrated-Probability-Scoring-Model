# Calibrated Probability Scoring Model

A machine-learning project that compares probability estimates from **Logistic Regression** and **Random Forest**, before and after calibration.

The project demonstrates two calibration methods:
- **Platt Scaling (sigmoid calibration)**
- **Isotonic Regression**

## Project structure

```text
Calibrated-Probability-Scoring-Model/
├── src/
│   └── train_calibration.py
├── outputs/
│   ├── metrics.csv
│   ├── reliability_diagrams.png
│   ├── probability_comparison.png
│   └── run_summary.json
├── .gitignore
├── README.md
├── REPORT.md
└── requirements.txt
```

## Dataset

The script uses the Wisconsin Diagnostic Breast Cancer dataset bundled with scikit-learn. No separate dataset download is required.

- Positive class (`1`): malignant
- Negative class (`0`): benign

**Important:** This is an educational machine-learning demonstration, not a medical diagnostic tool.

## Requirements

- Python 3.9 or newer
- pip

## Run on Windows (PowerShell)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/train_calibration.py
```

If PowerShell blocks virtual-environment activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

## Run on macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
python src/train_calibration.py
```

## What the program does

1. Loads the built-in breast cancer dataset.
2. Creates a stratified 75% training / 25% testing split.
3. Trains Logistic Regression and Random Forest classifiers.
4. Produces uncalibrated probabilities with `predict_proba()`.
5. Fits Platt and isotonic calibration using 5-fold cross-validation on training data.
6. Evaluates all probability sets on the same held-out test set.
7. Saves metrics and visualizations in `outputs/`.

## Evaluation metrics

| Metric | Meaning | Better result |
|---|---|---|
| Accuracy | Correct labels at a 0.5 probability threshold | Higher |
| ROC AUC | Ability to rank positive cases above negative cases | Higher |
| Brier Score | Mean squared error of predicted probabilities | Lower |
| Log Loss | Penalty for assigning low probability to the true class | Lower |
| ECE | Weighted calibration gap across 10 equal-width bins | Lower |

ECE is calculated as the weighted average absolute difference between each bin's mean predicted probability and its observed positive frequency. ECE depends on the chosen number and width of bins, so interpret it alongside the reliability diagram, Brier score, and log loss.

## Output files

- `outputs/metrics.csv` — numerical comparison of all six model/probability combinations.
- `outputs/reliability_diagrams.png` — calibration plots compared with the perfect-calibration diagonal.
- `outputs/probability_comparison.png` — histograms of predicted probabilities.
- `outputs/run_summary.json` — run configuration and metrics in JSON format.

## Good practices and limitations

- The final test partition is not used to fit the calibration mapping.
- Calibration is learned inside the training partition using cross-validation.
- Isotonic regression is flexible but can overfit when calibration data is limited.
- Calibration may not improve every metric or every dataset. Report the measured results rather than assuming calibration always helps.
- For real deployment, validate on representative data, monitor calibration over time, and choose decision thresholds based on the costs of errors.
