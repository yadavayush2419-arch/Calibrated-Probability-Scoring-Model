# Project Report: Calibrated Probability Scoring Model

## 1. Objective
The objective is to build classification models that output meaningful probability scores, compare uncalibrated and calibrated predictions, and evaluate whether predicted probabilities agree with observed event frequencies.

## 2. Dataset and application
The project uses the Wisconsin Diagnostic Breast Cancer dataset provided by scikit-learn. The target is binary: malignant is explicitly mapped to the positive class (`1`) and benign to `0` (the original scikit-learn target encoding is the reverse). This dataset is used only as an educational example; model predictions must not be used for real patient diagnosis.

## 3. Methodology
- Split the data into 75% training and 25% held-out testing, using stratification and a fixed random seed.
- Train Logistic Regression (with standardization) and Random Forest.
- Generate positive-class probabilities using `predict_proba()`.
- Apply sigmoid calibration (Platt scaling) through 5-fold cross-validation on the training partition.
- Compare raw and calibrated probabilities on the same untouched test set.

## 4. Evaluation measures
- **Reliability diagram:** plots mean predicted probability against observed positive frequency. The diagonal represents perfect calibration.
- **Expected Calibration Error (ECE):** divides predictions into 10 equal-width bins and calculates the weighted absolute gap between mean confidence and observed frequency. Lower is better.
- **Brier score:** mean squared error of probability predictions. Lower is better.
- **Log loss:** evaluates the likelihood assigned to the true class and strongly penalizes confident mistakes. Lower is better.
- **ROC AUC:** measures ranking/discrimination, not calibration.
- **Accuracy:** included at a 0.5 threshold for context, but does not measure probability calibration.

## 5. Results
Run `python src/train_calibration.py`. The script prints the measured test-set metrics and creates:
- `outputs/metrics.csv`
- `outputs/reliability_diagrams.png`
- `outputs/probability_comparison.png`

Insert or attach the generated metrics table and figures when submitting. Do not invent or manually estimate metric values.

## 6. Findings and discussion
Calibration adjusts the probability scale so that predictions are more consistent with observed frequencies. A model can rank cases well (high ROC AUC) but still be overconfident or underconfident. The reliability diagram and ECE help expose this mismatch, while Brier score and log loss summarize probability error.

Sigmoid calibration is a parametric method that maps model scores through a logistic function. It is generally less flexible than isotonic regression and can be more stable on modest datasets. Calibration is not guaranteed to improve every metric; the held-out test results determine whether it helped in this experiment.

## 7. Importance in decision-making
Probability thresholds support decisions such as prioritizing follow-up, reviewing suspicious transactions, or targeting customer-retention actions. If a model's 70% scores correspond to events occurring only 40% of the time, decisions based on those scores can be poorly allocated. Calibration makes risk estimates more interpretable, although thresholds must still reflect the costs of false positives and false negatives.

## 8. Conclusion
The project demonstrates two classifiers, probability prediction, post-hoc calibration, reliability diagrams, ECE, and complementary probability metrics. The most suitable model should be selected using both discrimination and calibration results, alongside the real-world costs of decisions.
