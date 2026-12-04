# Predicting Superconductor Critical Temperature ($T_c$) from Chemical Composition

**Lab Assignment №6 — Practical Foundation of the Final Exam (ML2, IITU)**

## Overview
Predicting the critical temperature ($T_c$) of superconductors from chemical composition is an open challenge in condensed matter physics and materials discovery: conventional BCS theory does not generalize to high-$T_c$ unconventional families (e.g., cuprates, iron-based pnictides), while *ab initio* DFT/Eliashberg calculations are too expensive for high-throughput screening.

Using the **UCI Superconductivity dataset** (ID 464; 21,263 raw / 21,197 deduplicated superconductors, 15,170 unique chemical compositions, 81 composition-derived physicochemical descriptors, target `critical_temp` in Kelvin), this project formulates a strictly leak-free **Composition-Grouped Supervised Tabular Regression** pipeline comparing three distinct model families:
1. **Linear Baseline:** Ridge Regression
2. **Gradient Boosted Decision Trees:** XGBoost (depth-wise) & LightGBM (leaf-wise)
3. **Deep Learning for Tabular Data:** PyTorch Pre-Activation Tabular ResNet (Gorishniy et al., 2021)

---

## Repository Structure

```text
├── notebooks/
│   └── lab6_superconductivity.ipynb      # Reproducible notebook (SEED = 42, Colab & local ready)
├── docs/
│   ├── final_report.md                   # Complete academic report (Markdown)
│   └── Lab6_Superconductivity_Report.pdf # Publication-quality standalone PDF report
├── figures/                              # All 8 high-resolution (150 DPI) EDA, model & SHAP plots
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

## Final Metrics Comparison (Strictly Leak-Free Composition-Grouped Protocol)

All four models were tuned inside the Development set (`18,005` rows / `12,894` unique compositions), evaluated via **5-Fold Composition-Grouped CV (`GroupKFold`, 0 shared compositions across folds)**, refitted on 100% of Dev using median CV iterations/epochs, and evaluated on an untouched **Composition-Grouped Holdout Test Set** (`3,192` rows / `2,276` unique compositions, 0 overlap) with physical non-negativity enforced ($\hat{T}_c \ge 0$ K).

| Model | Family | 5-Fold GroupCV RMSE (K) | 5-Fold GroupCV $R^2$ | Test RMSE (K) | Test MAE (K) | Test $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost Regressor** *(Best)* | GBDT (Depth-wise) | **9.413 ± 0.270** | **0.9256 ± 0.0057** | **9.883** | **5.407** | **0.9083** |
| **LightGBM Regressor** | GBDT (Leaf-wise) | 9.430 ± 0.236 | 0.9253 ± 0.0052 | 9.911 | 5.443 | 0.9078 |
| **PyTorch Tabular ResNet** | Deep Learning | 10.039 ± 0.388 | 0.9152 ± 0.0089 | 10.749 | 6.579 | 0.8915 |
| **Ridge Regression ($\alpha = 0.01$)** | Linear Baseline | 17.406 ± 0.383 | 0.7458 ± 0.0089 | 17.412 | 12.756 | 0.7154 |

### Literature Comparability (Full-Dataset 5-Fold CV, XGBoost)
- **Quantile-Stratified Row CV (Hamidieh-comparable):** `9.120 ± 0.121` K RMSE ($R^2 = 0.9292 \pm 0.0022$)
- **Composition-Grouped CV (0 overlap):** `9.321 ± 0.465` K RMSE ($R^2 = 0.9260 \pm 0.0058$) — exposing **`+0.201` K** optimistic leakage bias in row-level splitting
- *Hamidieh (2018) Reference (10-fold Row CV, XGBoost):* `~9.5` K RMSE ($R^2 \approx 0.92$)
