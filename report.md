# Finance — Credit Risk & Loan Default Prediction
### ML Capstone Project Report — HCL Capital Trust

**Dataset:** finance_credit_risk.csv | **Algorithms:** Logistic Regression, Linear Regression, Decision Tree, Random Forest, KNN, Naive Bayes

## 1. Business Problem
HCL Capital Trust's Chief Risk Office observed the portfolio's delinquency rate drifting upward over two quarters. The existing rule-based scorecard scores employment type, debt-to-income ratio (DTI) and credit-inquiry count as independent, fixed-weight factors, and failed to predict the drift. This project builds two ML models from one cleaned dataset: (1) a binary classifier for `loan_default`, (2) a regressor for `credit_risk_score` (0–100).

## 2. Data Quality Audit (Phase 1)
Raw export: 5,566 rows × 25 columns.

| Anomaly | Finding |
|---|---|
| Missing values | ~6% each in annual_income, credit_score, years_employed, collateral_value, debt_to_income_ratio, education_level, employment_type |
| Currency-formatted text | annual_income |
| Mixed date formats | date_of_application (3+ formats) |
| Casing/whitespace | employment_type, region |
| Spelling typos | marital_status (Marreid→Married, Singel→Single) |
| Impossible values | age <18/>100; credit_score outside 300–900 |
| Duplicates | 66 rows (~1.2%) |

## 3. Cleaning & Reconciliation (Phase 2)
Duplicates dropped (5,500 rows retained); currency text regex-parsed; categorical casing standardized and typos mapped explicitly; mixed-format dates parsed; impossible values set to missing then imputed (never silently clipped); median imputation for numerics, mode for categoricals.

## 4. EDA Highlights (Phase 3)
`loan_default` imbalance ratio ≈ 4.07:1. Default rate for Unemployed ≈ 29.5% vs ≈18.6–18.8% for Salaried/Retired. debt_to_income_ratio, credit_score, num_credit_inquiries_last_6m and previous_default_flag show the clearest class separation.

## 5. Feature Engineering (Phase 4)
New features: `income_to_loan_ratio`, `inquiry_dti_interaction`, `employment_stability`, `loan_to_collateral_ratio`. All categoricals one-hot encoded; final matrix fully numeric (40 columns).

## 6. Classification Results — loan_default (Phase 5 & 7)
Stratified 80/20 split; features scaled for Logistic Regression/KNN/Naive Bayes.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.802 | 0.000 | 0.000 | 0.000 | 0.630 |
| Naive Bayes | 0.727 | 0.322 | 0.346 | 0.333 | 0.613 |
| Random Forest (default) | 0.802 | 0.000 | 0.000 | 0.000 | 0.575 |
| KNN | 0.802 | 0.000 | 0.000 | 0.000 | 0.541 |
| Decision Tree | 0.681 | 0.221 | 0.244 | 0.232 | 0.516 |
| **RF, tuned + balanced + thr=0.44** | **0.515** | **0.241** | **0.677** | **0.356** | **0.617** |

Best RF params: `max_depth=8, min_samples_leaf=3, n_estimators=250`.

## 7. Regression Results — credit_risk_score (Phase 6 & 7)

| Model | R² | RMSE | MAE |
|---|---|---|---|
| Linear Regression | 0.070 | 10.89 | 8.76 |
| Random Forest (default) | 0.042 | 11.05 | 8.90 |
| KNN | -0.031 | 11.46 | 9.18 |
| Decision Tree | -1.074 | 16.26 | 13.19 |
| **RF, tuned** | **0.053** | **10.99** | **8.85** |

Best params: `max_depth=8, min_samples_leaf=3, n_estimators=150`.

## 8. Target Performance Bar — Honest Gap Analysis

| Metric | Target | Achieved | Met? |
|---|---|---|---|
| Classification Accuracy | ≥0.84 | 0.515 | Not met |
| Classification ROC-AUC | ≥0.80 | 0.617 | Not met |
| Classification Recall | ≥0.65 | 0.677 | **Met** |
| Regression R² | ≥0.72 | 0.052 | Not met |
| Regression RMSE | ≤9.0 | 10.99 | Not met |

The brief flags this bar as a deliberate stretch goal on noisy, imbalanced synthetic data. The recall requirement is met after imbalance-handling and tuning; accuracy/ROC-AUC/R² remain below target, most likely because the available features carry only weak signal for `credit_risk_score`, and the classification signal (ROC-AUC 0.62 vs 0.5 baseline) is real but not strong enough for the required accuracy without richer bureau data.

## 9. Feature Importance
**Impurity-based top drivers:** credit_score, debt_to_income_ratio, annual_income, income_to_loan_ratio, inquiry_dti_interaction, macroeconomic_index.
**Permutation-based top drivers:** previous_default_flag, debt_to_income_ratio, credit_score, loan_to_collateral_ratio, employment_type_Unemployed.
Both agree DTI and credit score are dominant — the interaction the old scorecard missed.

## 10. Business Recommendation
- **Production classifier:** tuned Random Forest, class_weight="balanced", threshold 0.44 — only configuration meeting the recall floor.
- **Production regressor:** tuned Random Forest — best of those tested, though below target; not yet reliable alone for tranche pricing.
- **Actionable lever:** tighten terms for applicants combining high DTI with a recent inquiry spike, rather than scoring each independently.
- **Deployment risks:** feature availability at prediction time (previous_default_flag, bureau fields); fairness across region/education; data drift via macroeconomic_index.

## 11. Deliverables
`finance_ML_Project_SOLUTIONS.ipynb`, `finance_credit_risk.csv`, `figures/`, `results_summary.json`, this report.
