# Project Report: Calibrated Probability Scoring Model

## 1. Introduction and objective

Many machine-learning applications need reliable probability estimates rather than only a predicted class. For example, a business may need a customer's likelihood of churn, or a bank may need a transaction risk score. A model can rank examples correctly but still produce probabilities that are too high or too low.

The objective of this project is to train two classifiers, calibrate their probability outputs, and compare the results using calibration diagrams and numerical metrics.

## 2. Dataset

The project uses the Wisconsin Diagnostic Breast Cancer dataset included in scikit-learn. The original target encoding is converted so that malignant is the positive class (`1`) and benign is the negative class (`0`). The dataset is split into 75% training data and 25% held-out test data using stratification.

This is an educational example only. The model is not validated or approved for medical diagnosis.

## 3. Models and calibration methods

### Classification models
1. **Logistic Regression:** a linear classification model that estimates class probabilities.
2. **Random Forest:** a tree-ensemble model that combines predictions from multiple decision trees.

### Calibration methods
1. **Platt Scaling (sigmoid):** learns a logistic mapping from model scores to calibrated probabilities.
2. **Isotonic Regression:** learns a flexible, non-parametric monotonic mapping from scores to probabilities.

Both calibration methods use 5-fold cross-validation within the training partition. The held-out test partition is reserved for final evaluation.

## 4. Evaluation metrics

- **Reliability diagram:** compares mean predicted probability with observed positive frequency. Perfect calibration follows the diagonal.
- **Expected Calibration Error (ECE):** weighted absolute difference between confidence and observed frequency across 10 equal-width bins. Lower is better.
- **Brier Score:** mean squared error of probability estimates. Lower is better.
- **Log Loss:** penalizes confident incorrect predictions. Lower is better.
- **ROC AUC:** measures ranking/discrimination, not calibration. Higher is better.
- **Accuracy:** measures correct class labels at a 0.5 threshold; it does not by itself measure probability quality.

## 5. Results

Run the program with `python src/train_calibration.py`. The script creates `outputs/metrics.csv`, which contains the measured test-set results for both classifiers and all three probability types (uncalibrated, Platt calibrated, and isotonic calibrated).

Attach the generated metrics CSV and the two generated PNG figures when submitting. Use the values produced by your own run; do not estimate or invent results.

## 6. Discussion

Calibration adjusts probability estimates so that groups of predictions with similar confidence better match the observed frequency of the positive class. A classifier can have a strong ROC AUC while still being overconfident or underconfident.

Platt Scaling is a relatively simple parametric approach. Isotonic Regression is more flexible, but its flexibility can overfit when the calibration sample is small. The reliability diagrams, ECE, Brier Score, and Log Loss should be considered together. Calibration is not guaranteed to improve every metric on every dataset.

## 7. Real-world importance

Probability thresholds are used to prioritize actions in finance, marketing, operations, and healthcare. If predictions near 70% correspond to positive outcomes only 40% of the time, decisions based on those scores may allocate resources poorly. Well-calibrated scores make risk estimates more interpretable, but the final decision threshold should also reflect the costs of false positives and false negatives.

## 8. Conclusion

This project demonstrates probability prediction from two classification algorithms and applies both Platt Scaling and Isotonic Regression. It evaluates the results using reliability diagrams, ECE, Brier Score, Log Loss, ROC AUC, and accuracy. The preferred model should be selected from the measured test results, considering both ranking quality and probability reliability.
