# Finance — Credit Risk & Loan Default Prediction (ML Capstone)

Solution for the HCL Capital Trust credit-risk capstone brief (see `finance_Project_Brief.docx`).

## Contents
- `finance_ML_Project_SOLUTIONS.ipynb` — fully executed notebook, Phases 1–8 (data audit, cleaning,
  EDA, feature engineering, classification + regression modeling, imbalance handling, grid-search
  tuning, feature importance, business recommendation).
- `finance_credit_risk.csv` — raw dataset (as provided).
- `figures/` — EDA and model-evaluation charts.
- `results_summary.json` — machine-readable metrics summary.
- `report.md` — the written project report (also available as a Claude Doc).

## Headline results

**Classification (`loan_default`)** — best model: tuned Random Forest, `class_weight="balanced"`,
decision threshold 0.44.

| Metric | Value |
|---|---|
| Accuracy | 0.515 |
| Precision | 0.241 |
| Recall | 0.677 |
| F1 | 0.356 |
| ROC-AUC | 0.617 |

**Regression (`credit_risk_score`)** — best model: tuned Random Forest.

| Metric | Value |
|---|---|
| R² | 0.053 |
| RMSE | 10.99 |
| MAE | 8.85 |

Target-bar check: only the classification recall target (≥0.65) is met; accuracy, ROC-AUC, R² and RMSE
fall short of the brief's stretch-goal bar. See `report.md` / `results_summary.json` for the full
gap-analysis.

## Reproduce
```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute finance_ML_Project_SOLUTIONS.ipynb
```
