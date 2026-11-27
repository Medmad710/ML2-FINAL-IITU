# Predicting Superconductor Critical Temperature ($T_c$) from Chemical Composition

**Lab Assignment №6 — Practical Foundation of the Final Exam (ML2, IITU)**

## Overview
Predicting the critical temperature ($T_c$) of superconductors from chemical composition is an open challenge in condensed matter physics and materials discovery: conventional BCS theory does not generalize to high-$T_c$ unconventional families (e.g., cuprates, iron-based pnictides), while *ab initio* DFT/Eliashberg calculations are too expensive for high-throughput screening.

Using the **UCI Superconductivity dataset** (ID 464; 21,263 superconductors, 81 composition-derived physicochemical descriptors, target `critical_temp` in Kelvin), this project formulates a leak-free **Supervised Tabular Regression** pipeline comparing three distinct model families:
1. **Linear Baseline:** Ridge Regression
2. **Gradient Boosted Decision Trees:** XGBoost (depth-wise) & LightGBM (leaf-wise)
3. **Deep Learning for Tabular Data:** PyTorch Tabular ResNet (following Gorishniy et al., 2021)

---

## Repository Structure

```text
├── notebooks/
│   └── lab6_superconductivity.ipynb      # Fully executed, reproducible notebook (SEED = 42)
├── docs/
│   ├── final_report.md                   # Complete academic report (Markdown)
│   └── Lab6_Superconductivity_Report.pdf # Publication-quality standalone PDF report
├── figures/                              # All 7 high-resolution (150 DPI) EDA & model plots
├── data/
│   └── results_summary.json              # Machine-readable summary of all metrics & diagnostics
├── requirements.txt                      # Python dependencies
├── .gitignore                            # Excludes raw train.csv (auto-downloaded by notebook)
└── README.md
```

---

## Quick Reproduction

```bash
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute --inplace notebooks/lab6_superconductivity.ipynb
```

> **Note:** `data/train.csv` is excluded from version control and is automatically downloaded from the UCI Machine Learning Repository (ID 464) on the first run.

---

## Final Test Metrics Comparison

All primary models were evaluated on a deduplicated, quantile-stratified **70% / 15% / 15%** Train/Val/Test split ($N = 21{,}197$, `SEED = 42`). To assess composition-level leakage across 6,093 duplicate feature vectors, we also evaluated our best model (**LightGBM**) on a strict **Composition-Grouped Split** (`GroupShuffleSplit` with 0 shared compositions across splits).

| Model / Evaluation Protocol | Family | Val RMSE (K) | Test RMSE (K) | Test MAE (K) | Test $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **LightGBM Regressor** *(Stratified Split — Best)* | GBDT (Leaf-wise) | **9.311** | **9.181** | **5.345** | **0.9282** |
| **XGBoost Regressor** *(Stratified Split)* | GBDT (Depth-wise) | 9.351 | 9.208 | 5.437 | 0.9278 |
| **PyTorch Tabular ResNet** *(Stratified Split)* | Deep Learning | 10.004 | 9.913 | 5.864 | 0.9163 |
| **Ridge Regression ($\alpha = 0.1$)** *(Stratified Split)* | Linear Baseline | 17.855 | 17.123 | 13.073 | 0.7503 |
| **LightGBM Regressor** *(Composition-Grouped Split, 0 overlap)* | GBDT (Leaf-wise) | 9.838 | **9.292** | **5.433** | **0.9233** |
| *Hamidieh (2018) — XGBoost (10-fold CV)* | *Literature Ref.* | *—* | *~9.5* | *—* | *~0.92* |
