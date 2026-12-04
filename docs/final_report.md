# Lab Assignment №6: Practical Foundation of the Final Exam

**Project Topic:** Predicting the Critical Temperature ($T_c$) of Superconductors from Chemical Composition  
**Dataset:** UCI Machine Learning Repository — Superconductivity Data (ID 464; `train.csv`, $N = 21{,}263$ raw / $21{,}197$ deduplicated samples, $15{,}170$ unique compositions, $d = 81$ features)  
**Reproducible Notebook:** [`notebooks/lab6_superconductivity.ipynb`](../notebooks/lab6_superconductivity.ipynb) (global seed `SEED = 42`, executed on Google Colab T4 GPU)

---

## Section 1: Problem Statement

### 1.1 Scientific Context & Motivation
Superconductors exhibit zero electrical resistance and expel magnetic fields (the Meissner effect) below a material-specific **critical temperature ($T_c$)**. Discovering materials with high $T_c$ has transformative implications for lossless power transmission, magnetic levitation, medical imaging (MRI), and quantum computing.

However, predicting $T_c$ from chemical composition remains an open challenge in condensed matter physics and materials discovery:
- **No Universal Analytical Theory:** While Bardeen–Cooper–Schrieffer (BCS) theory explains conventional phonon-mediated low-$T_c$ superconductors, it fails to provide a universal closed-form predictive framework for unconventional high-$T_c$ families (such as cuprates and iron-based pnictides/chalcogenides).
- **Computational Bottleneck of First-Principles Methods:** *Ab initio* quantum-mechanical simulations—such as Density Functional Theory (DFT) coupled with Migdal–Eliashberg calculations—are computationally prohibitive for high-throughput screening across hundreds of thousands of candidate compounds, and they often require known crystal structures rather than chemical formulas alone.

Data-driven machine learning provides a fast, scalable surrogate capable of learning non-linear structure–property relationships directly from composition-derived physicochemical descriptors, enabling rapid candidate prioritization before costly experimental synthesis or DFT verification.

### 1.2 Input Features ($X$)
The UCI Superconductivity dataset (`train.csv`, originally compiled from the NIMS SuperCon database by Hamidieh, 2018) consists of $N = 21{,}263$ raw records ($21{,}197$ after exact-row deduplication), each represented by **$d = 81$ numerical features** derived solely from the material's chemical formula—specifically **1 discrete integer feature** (`number_of_elements`) and **80 continuous physicochemical descriptors** (with two integer-valued range descriptors, `range_atomic_radius` and `range_Valence`, stored as `int64` alongside 79 `float64` columns):

- **1 Discrete Integer Feature:** `number_of_elements` — the count of distinct chemical elements present in the compound.
- **80 Continuous Physicochemical Descriptors ($8 \text{ properties} \times 10 \text{ aggregations}$):** Derived from 8 fundamental elemental properties:
  1. **Atomic Mass** (`atomic_mass`)
  2. **First Ionization Energy** (`fie`)
  3. **Atomic Radius** (`atomic_radius`)
  4. **Density** (`Density`)
  5. **Electron Affinity** (`ElectronAffinity`)
  6. **Fusion Heat** (`FusionHeat`)
  7. **Thermal Conductivity** (`ThermalConductivity`)
  8. **Valence** (`Valence`)

For each of the 8 elemental properties, **10 statistical aggregations** are computed across the constituent elements—5 unweighted and 5 weighted by the stoichiometric atomic fractions in the chemical formula:

| Aggregation Family | Unweighted Statistics (5) | Stoichiometrically Weighted Statistics (5) |
| :--- | :--- | :--- |
| **Central Tendency** | Mean, Geometric Mean | Weighted Mean, Weighted Geometric Mean |
| **Dispersion / Spread** | Range, Standard Deviation | Weighted Range, Weighted Standard Deviation |
| **Distributional Disorder** | Entropy | Weighted Entropy |

### 1.3 Target Variable ($y$) & Task Type
- **Target Variable:** `critical_temp` ($y = T_c \in \mathbb{R}_{\ge 0}$), a continuous, strictly non-negative scalar measured in **Kelvin (K)**.
- **Machine Learning Task Type:** **Supervised Tabular Regression**, learning a mapping $f: \mathbb{R}^{81} \rightarrow \mathbb{R}_{\ge 0}$ from composition-derived physicochemical descriptors to $T_c$, with physical non-negativity enforced via $\hat{T}_c = \max(\hat{y}, 0)$ K.

### 1.4 Evaluation Metrics
Let $y_i$ denote true $T_c$, $\hat{y}_i = \max(\hat{y}_{i,\text{raw}}, 0)$ predicted $T_c$, $\bar{y}$ the sample mean, and $n$ the evaluation sample size.

- **Primary Metric — Root Mean Squared Error (RMSE):**
  $$
  \text{RMSE} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}
  $$
  Interpretable directly in physical units of **Kelvin (K)**, quadratically penalizes large prediction errors on rare high-$T_c$ superconductors, and matches the primary benchmark reported in Hamidieh (2018).
- **Secondary Metric — Mean Absolute Error (MAE):**
  $$
  \text{MAE} = \frac{1}{n} \sum_{i=1}^{n} |y_i - \hat{y}_i|
  $$
  Provides an outlier-robust measure of typical error magnitude in Kelvin.
- **Secondary Metric — Coefficient of Determination ($R^2$):**
  $$
  R^2 = 1 - \frac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2}
  $$
  Offers a dimensionless, scale-free measure of explained variance for cross-study comparison with Hamidieh (2018) and Stanev et al. (2018).

---

## Section 2: Literature Review

This review synthesizes five peer-reviewed foundational works: three algorithmic papers underpinning our model families (XGBoost, LightGBM, and Tabular Deep Learning) and two domain-specific superconductivity studies establishing empirical benchmarks on SuperCon-derived data.

### 2.1 Foundational Algorithm & Architecture Papers

#### 1. Chen & Guestrin (2016) — *XGBoost: A Scalable Tree Boosting System*
- **Problem Solved:** Classical GBDTs struggled to scale to large, high-dimensional datasets, lacked explicit regularization of tree complexity, and handled sparse data inefficiently.
- **Method That Worked:** Introduced a second-order regularized objective penalizing leaf count and $L_2$ leaf weights, combined with weighted quantile sketch approximate split finding, sparsity-aware split finding, and cache-aware block storage.
- **Why It Fits Our Project:** Established the original UCI Superconductivity benchmark (Hamidieh, 2018); its $L_1$/$L_2$ leaf regularization and `colsample_bytree` directly manage our 81 correlated physicochemical descriptors, achieving our best 5-fold GroupKFold CV and Holdout Test RMSE.

#### 2. Ke et al. (2017) — *LightGBM: A Highly Efficient Gradient Boosting Decision Tree*
- **Problem Solved:** Exact split scanning over all instances and features created a severe training bottleneck in traditional GBDTs.
- **Method That Worked:** Combined histogram-based binning and leaf-wise tree growth with Gradient-based One-Side Sampling (GOSS) and Exclusive Feature Bundling (EFB), accelerating training up to $20\times$ while preserving or improving accuracy.
- **Why It Fits Our Project:** Provides a fast leaf-wise GBDT counterpart to depth-wise XGBoost, performing statistically tied with XGBoost (within 0.017 K CV RMSE) under composition-grouped evaluation.

#### 3. Gorishniy, Rubachev, Khrulkov, & Babenko (2021) — *Revisiting Deep Learning Models for Tabular Data*
- **Problem Solved:** Inconsistent benchmarks and weak baselines left unclear whether deep learning architectures truly rival GBDTs on tabular data.
- **Method That Worked:** Under uniform hyperparameter tuning and Gaussian quantile preprocessing (`QuantileTransformer`), a clean **Pre-Activation Tabular ResNet** (`BatchNorm -> Linear -> ReLU -> Dropout -> Linear -> Dropout` + identity skip) and **FT-Transformer** outperformed many complex specialized DL models, while GBDTs remained highly competitive.
- **Why It Fits Our Project:** Directly defines our PyTorch **Pre-Activation Tabular ResNet** architecture and motivates our empirical comparison of `QuantileTransformer` vs. `StandardScaler` for tabular deep learning.

### 2.2 Domain-Specific Superconductivity Studies

#### 4. Hamidieh (2018) — *A data-driven statistical model for predicting the critical temperature of a superconductor*
- **Problem Solved:** Lack of a standardized, open tabular ML benchmark for predicting $T_c$ across diverse superconductor classes solely from chemical formulas.
- **Method That Worked:** Created our exact 21,263-sample, 81-feature dataset from NIMS SuperCon. In standard row-level 10-fold CV, Multiple Linear Regression achieved $\text{RMSE} \approx 17.7\text{ K}$ ($R^2 \approx 0.73$), whereas XGBoost achieved $\text{RMSE} \approx 9.5\text{ K}$ ($R^2 \approx 0.92$).
- **Why It Fits Our Project:** Sets our quantitative reference benchmarks and motivates our direct comparison between row-stratified CV and strict composition-grouped CV (Section 5.5).

#### 5. Stanev et al. (2018) — *Machine learning modeling of superconducting critical temperature*
- **Problem Solved:** Rapid high-throughput screening of inorganic compounds and evaluating generalization across physically distinct superconducting families.
- **Method That Worked:** Using SuperCon + Magpie descriptors, Random Forest models achieved $\sim 92\%$ accuracy/F1 on $T_c \ge 10\text{ K}$ classification and $R^2 \approx 0.88$ on unified regression, while family-specific models revealed higher error variance in cuprate ($R^2 < 0.80$) and iron-based ($R^2 \approx 0.74$) regimes than in low-$T_c$ materials ($R^2 \approx 0.85$).
- **Why It Fits Our Project:** Motivates our regime-stratified error analysis (Low `<10 K`, Moderate `10–40 K`, High `40–80 K`, Very High `>=80 K`) and strict composition-grouped evaluation.

### 2.3 Literature Synthesis Table

| Source | Category | Core Method | Key Relevance to Our Project |
| :--- | :--- | :--- | :--- |
| **Chen & Guestrin (2016)** | Foundational Algorithm | XGBoost (regularized 2nd-order GBDT) | Depth-wise GBDT benchmark; achieved our best 5-fold GroupKFold CV (9.413 K) & Holdout Test RMSE (9.883 K). |
| **Ke et al. (2017)** | Foundational Algorithm | LightGBM (histogram binning, leaf-wise growth, GOSS/EFB) | Fast leaf-wise GBDT counterpart; statistically tied with XGBoost (9.430 K GroupKFold CV). |
| **Gorishniy et al. (2021)** | Foundational Architecture | Pre-Activation Tabular ResNet + QuantileTransformer | Exact blueprint for our PyTorch ResNet; `QuantileTransformer` improved ResNet Val RMSE by ~1.0 K. |
| **Hamidieh (2018)** | Domain Benchmark | 81 composition features + XGBoost vs. Linear Regression | Origin of our dataset; reference benchmarks (Linear: ~17.7 K, XGBoost: ~9.5 K in row-level CV). |
| **Stanev et al. (2018)** | Domain Study | Random Forest ($T_c \ge 10\text{ K}$ & regression, $R^2 \approx 0.88$) | Highlights regime-dependent prediction error across low-$T_c$, cuprate, and iron-based families. |

---

## Section 3: Exploratory Data Analysis

### 3.1 Structural Audit & Deduplication
Programmatic inspection of `data/train.csv` confirmed the following structure:
- **Raw Dimensions:** `21,263 rows × 82 columns` (81 features + 1 target `critical_temp`).
- **Data Types:** `79 float64` columns and `3 int64` columns (`number_of_elements`, `range_atomic_radius`, `range_Valence`).
- **Missing Values & Categoricals:** **0 missing values** across all 1,743,566 cells and **0 categorical/object columns**.
- **Exact Duplicate Rows:** **66 exact duplicate rows** (`0.31%` of raw data) were removed immediately before EDA statistics and splitting, yielding **`21,197` deduplicated samples**.
- **Repeated Chemical Compositions:** Even after exact-row deduplication, **`6,027` repeated 81-feature vectors** remain across **`15,170` unique chemical compositions** (`6,093` in raw data)—reflecting identical stoichiometries measured at different $T_c$ values due to synthesis conditions, crystal phase, or experimental variance. This directly motivates our **Composition-Grouped** primary evaluation protocol (Section 4).

### 3.2 Target Variable Distribution (`critical_temp`)
Summary statistics on the deduplicated dataset (`N = 21,197`): **min = 0.00021 K**, **Q1 = 5.38 K**, **median = 20.00 K**, **mean = 34.49 K**, **Q3 = 63.00 K**, **std = 34.28 K**, **max = 185.00 K**, and **skewness = 0.856**.

![Target Distribution](../figures/eda_target_distribution.png)

**Takeaway:** `critical_temp` is strictly positive and right-skewed (median 20.0 K vs. mean 34.49 K), with **36.3%** of materials below 10 K (conventional superconductors) and **16.7%** at or above 80 K (high-$T_c$ cuprates, up to 185 K). This motivates enforcing physical non-negativity ($\hat{T}_c \ge 0$ K), empirically testing a `log1p(T_c)` target transform, and evaluating errors by temperature regime.

### 3.3 Outlier Analysis
An IQR-based audit across all 81 features on the deduplicated dataset found a median feature outlier rate of **2.31%**, with **31 of 81 features** exceeding 5% IQR outliers (led by `std_Density` at **16.54%**, `wtd_entropy_ElectronAffinity` at **16.21%**, `gmean_atomic_mass` at **15.68%**, `range_Density` at **13.65%**, and `wtd_std_FusionHeat` at **12.40%**).

![Feature Outliers Boxplots](../figures/eda_outliers_boxplots.png)

**Takeaway:** Heavy tails across physicochemical descriptors reflect genuine material families (e.g., copper/silver oxides and heavy rare-earth compounds) rather than sensor corruption. We preserve all valid observations and empirically validate scaling/clipping choices in Section 4.

### 3.4 Correlation Analysis & Multicollinearity

![Top 15 Feature Correlations](../figures/eda_top_correlations.png)

**Takeaway:** Thermal conductivity dispersion (`wtd_std_ThermalConductivity`, $r = +0.721$; `range_ThermalConductivity`, $r = +0.687$; `std_ThermalConductivity`, $r = +0.653$) and atomic radius spread (`range_atomic_radius`, $r = +0.653$) show the strongest positive linear associations with $T_c$, whereas valence averages (`wtd_mean_Valence`, $r = -0.632$) correlate negatively—aligning with high-$T_c$ cuprate chemistry.

![Correlation Heatmap](../figures/eda_correlation_heatmap.png)

**Takeaway:** Across all 81 features, **74 pairs exceed $|r| > 0.90$** and **159 pairs exceed $|r| > 0.80$**. Because tree gain importance can arbitrarily split credit among highly collinear features, we pair native gain importance with **SHAP values** in Section 5.4.

---

## Section 4: Strictly Leak-Free Composition-Grouped Split & Preprocessing

1. **Deduplication & Composition Grouping:** All **66 exact duplicates** were removed (`21,263 -> 21,197` rows), and every unique 81-feature vector was assigned an integer `comp_group` ID (`15,170` unique compositions).
2. **Outer Composition-Grouped Holdout Split (85% Dev / 15% Test):** Using `GroupShuffleSplit(test_size=0.15, random_state=42)`:
   - **Development (85% of groups):** `18,005` rows across `12,894` unique compositions (used for tuning and 5-fold `GroupKFold` CV).
   - **Holdout Test (15% of groups):** `3,192` rows across `2,276` unique compositions (strictly untouched during tuning and CV; **0 shared compositions** with Dev, verified by assertion).
3. **5-Fold Composition-Grouped Cross-Validation (`GroupKFold`):** All 4 model families were evaluated on the exact same 5 composition-grouped folds inside Dev (`0` overlapping compositions per fold), reporting `mean ± std` metrics. All scalers were fitted **strictly inside each training fold**.
4. **Preprocessing & Target-Scale Validation Ablations (Fold 0 of Dev, with $\alpha$ tuned per scaler for Ridge):**

| Preprocessing Strategy (Ridge, Fold 0) | Best $\alpha$ | Val RMSE (K) | Val MAE (K) | Val $R^2$ | Raw Negs Clipped |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **StandardScaler (preserve outliers)** | **1.0** | **17.467** | **12.904** | **0.7392** | 317 |
| RobustScaler (IQR scaling) | 0.1 | 17.473 | 12.930 | 0.7390 | 327 |
| 1st–99th Percentile Clipping + StandardScaler | 1.0 | 17.490 | 12.999 | 0.7385 | 341 |
| QuantileTransformer (normal) | 10.0 | 17.601 | 13.206 | 0.7352 | 332 |

| Target Scale (LightGBM, Fold 0) | Val RMSE (K) | Val MAE (K) | Val $R^2$ | Raw Negs Clipped |
| :--- | :---: | :---: | :---: | :---: |
| **Raw `critical_temp` (K) + `clip(>=0)`** | **9.616** | **5.433** | **0.9210** | 15 |
| `log1p(critical_temp)` $\rightarrow$ `expm1` | 10.361 | 5.764 | 0.9082 | 0 |

Preserving physical extremes with `StandardScaler` was optimal for Ridge, whereas `QuantileTransformer(output_distribution="normal")` proved dramatically superior for PyTorch Tabular ResNet (Section 5.1). Training on raw $T_c$ (K) with post-hoc non-negativity clipping ($\hat{T}_c = \max(\hat{y}, 0)$) outperformed `log1p(T_c)` by **0.745 K RMSE** because log-space optimization under-penalizes large absolute Kelvin errors in the high-$T_c$ tail.

---

## Section 5: Model Training, Tuning, Comparison & Interpretability

### 5.1 Hyperparameter Tuning, Refitting Protocol & Learning Curves
Every model family was tuned on grouped validation data inside Dev (`SEED = 42`), evaluated via **5-Fold `GroupKFold` CV**, and then refitted on **100% of Dev** using the median optimal iteration/epoch count from CV (eliminating early-stopping leakage into Test):

1. **Ridge Regression (Linear Baseline):** Tuned $\alpha \in [0.01, 1000]$ via 5-fold `GroupKFold` CV with per-fold `StandardScaler`; best $\alpha = 0.01$. Enforcing physical non-negativity ($\hat{T}_c \ge 0$ K) clipped **315 negative test predictions** and directly reduced Test RMSE from `17.741` K to **`17.412` K** (`-0.329` K).
2. **XGBoost Regressor (Depth-wise GBDT):** Tuned across 6 configurations varying `max_depth`, `learning_rate`, `min_child_weight`, `colsample_bytree`, and `reg_lambda`. Best config (`d10_lr003_mcw5_col06`: `max_depth=10`, `lr=0.03`, `min_child_weight=5`, `subsample=0.8`, `colsample_bytree=0.6`, `reg_alpha=0.1`, `reg_lambda=5.0`) achieved Fold 0 Val RMSE `9.535` K (vs. `9.654` K for the untuned default), CV best iterations `[508, 682, 577, 386, 443]`, median refit = **508** rounds.
3. **LightGBM Regressor (Leaf-wise GBDT):** Tuned across 6 configurations varying `num_leaves`, `learning_rate`, `min_child_samples`, `colsample_bytree`, and `reg_lambda`. Best config (`nl127_lr003_mcs20_col06`: `num_leaves=127`, `lr=0.03`, `min_child_samples=20`, `subsample=0.8`, `colsample_bytree=0.6`, `reg_alpha=0.1`, `reg_lambda=5.0`) achieved Fold 0 Val RMSE `9.544` K (vs. `9.727` K for `num_leaves=31`), CV best iterations `[848, 668, 543, 535, 599]`, median refit = **599** rounds.
4. **PyTorch Pre-Activation Tabular ResNet (Gorishniy et al., 2021):** Implemented exact pre-activation blocks (`BatchNorm1d -> Linear -> ReLU -> Dropout -> Linear -> Dropout` + identity skip) and tuned across 4 configurations. Confirming Gorishniy et al. (2021), `QuantileTransformer(output_distribution="normal")` outperformed `StandardScaler` by **nearly 1.0 K** (`10.067` K vs. `11.042` K on Fold 0). Best config (`d256_b2_do010_qt`: `hidden_dim=256`, `n_blocks=2`, `dropout=0.10`, `lr=2e-3`, `285,953` trainable parameters) triggered **natural early stopping on every configuration and fold** (`max_epochs=400`, `patience=25`; CV best epochs `[153, 185, 132, 184, 234]`, median refit = **184** epochs with `CosineAnnealingLR`).

![Training Curves](../figures/training_curves.png)

**Takeaway:** All three non-linear models converge smoothly with natural early stopping (`early_stopped = True` on Fold 0 for XGBoost at iter 508, LightGBM at iter 848, and Tabular ResNet at epoch 153 with `eval()`-mode Train RMSE). Both GBDTs reach ~9.53–9.54 K Fold 0 Val RMSE compared to 10.07 K for the Pre-Activation Tabular ResNet.

### 5.2 Unified 5-Fold GroupKFold CV & Unseen Holdout Test Comparison Table

| Model | Family | 5-Fold GroupCV RMSE (K) | 5-Fold GroupCV MAE (K) | 5-Fold GroupCV $R^2$ | Holdout Test RMSE (K) | Holdout Test MAE (K) | Holdout Test $R^2$ | Raw Negs Clipped |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **XGBoost Regressor** *(Best)* | GBDT (Depth-wise) | **9.413 ± 0.270** | **5.438 ± 0.189** | **0.9256 ± 0.0057** | **9.883** | **5.407** | **0.9083** | 8 |
| **LightGBM Regressor** | GBDT (Leaf-wise) | 9.430 ± 0.236 | 5.466 ± 0.199 | 0.9253 ± 0.0052 | 9.911 | 5.443 | 0.9078 | 12 |
| **PyTorch Tabular ResNet** | Deep Learning | 10.039 ± 0.388 | 6.363 ± 0.288 | 0.9152 ± 0.0089 | 10.749 | 6.579 | 0.8915 | 127 |
| **Ridge Regression ($\alpha = 0.01$)** | Linear Baseline | 17.406 ± 0.383 | 12.880 ± 0.224 | 0.7458 ± 0.0089 | 17.412 | 12.756 | 0.7154 | 315 |

**Key Observation:** Selected strictly by 5-fold Composition-Grouped CV RMSE, **XGBoost Regressor** (`9.413 ± 0.270` K) is our winning model, while **LightGBM** (`9.430 ± 0.236` K) is **statistically tied** within `0.017` K (well inside the `±0.25` K fold standard deviation). Both GBDTs cut error by **~46%** relative to Ridge (`17.406` K) and outperform the tuned Pre-Activation Tabular ResNet (`10.039 ± 0.388` K) by `~0.63` K CV RMSE (`~0.87` K on unseen Test).

### 5.3 Best Model Residual & Regime Error Analysis (XGBoost on Unseen Grouped Test Set)

| $T_c$ Regime | Test Samples | Test RMSE (K) | Test MAE (K) |
| :--- | :---: | :---: | :---: |
| **Low (`< 10 K`)** | 1,193 | **4.757** | **2.458** |
| **Moderate (`10–40 K`)** | 991 | 10.493 | 5.654 |
| **High (`40–80 K`)** | 553 | 12.511 | 8.939 |
| **Very High (`>= 80 K`)** | 455 | 13.997 | 8.307 |

![Best Model Residuals](../figures/best_model_residuals.png)

**Takeaway:** XGBoost predictions track the $y = \hat{y}$ diagonal tightly across the full temperature spectrum with zero-centered residuals and strictly non-negative outputs. Errors grow monotonically with $T_c$—from `4.76` K RMSE in the conventional low-$T_c$ regime (`<10 K`) to `14.00` K RMSE in the unconventional very-high-$T_c$ regime (`>=80 K`), confirming Stanev et al. (2018)'s observation that cuprates and doped high-$T_c$ compounds exhibit larger intrinsic variance from composition-only descriptors.

### 5.4 Best Model Interpretability: Gain Importance vs. SHAP Values (XGBoost)

![Best Model Feature Importance](../figures/best_model_feature_importance.png)

![Best Model SHAP Summary](../figures/best_model_shap.png)

| Rank | Feature (Gain Importance) | Relative Gain (%) | Feature (SHAP Importance) | Mean $|$SHAP$|$ (K) |
| :---: | :--- | :---: | :--- | :---: |
| 1 | `range_ThermalConductivity` | 63.57% | `range_ThermalConductivity` | **9.69 K** |
| 2 | `range_atomic_radius` | 11.53% | `wtd_std_ThermalConductivity` | **4.44 K** |
| 3 | `wtd_std_ThermalConductivity` | 4.75% | `range_atomic_radius` | **3.57 K** |
| 4 | `wtd_gmean_ThermalConductivity` | 1.41% | `wtd_std_ElectronAffinity` | **1.97 K** |
| 5 | `std_atomic_mass` | 1.28% | `wtd_gmean_Valence` | **1.91 K** |

**Takeaway:** Comparing native Gain importance against **SHAP (`TreeExplainer`)** clearly exposes the effect of multicollinearity: Gain concentrates `63.57%` on `range_ThermalConductivity` while assigning only `4.75%` to `wtd_std_ThermalConductivity` and `0.91%` to `wtd_gmean_Valence`. SHAP distributes predictive impact far more faithfully across correlated physical drivers—confirming that thermal conductivity contrast (`range` & `wtd_std`), atomic size disparity (`range_atomic_radius`), electron affinity dispersion, and low weighted valence (`wtd_gmean_Valence`, `wtd_mean_Valence`) jointly drive high-$T_c$ predictions.

### 5.5 Literature Comparability: Composition-Grouped CV vs. Row-Stratified CV
To compare fairly against Hamidieh (2018)'s row-level 10-fold CV ($\text{RMSE} \approx 9.5$ K, $R^2 \approx 0.92$) and quantify the exact optimism caused by shared compositions across folds, we evaluated our winning **XGBoost** model under both 5-fold protocols on the full deduplicated dataset (`N = 21,197`):

| 5-Fold CV Protocol (XGBoost) | Shared Compositions | CV RMSE (K) | CV MAE (K) | CV $R^2$ |
| :--- | :--- | :---: | :---: | :---: |
| **Quantile-Stratified Row CV** *(Hamidieh-comparable)* | Yes (leakage across folds) | **9.120 ± 0.121** | **5.120 ± 0.076** | **0.9292 ± 0.0022** |
| **Composition-Grouped CV** *(Strict, 0 overlap)* | 0 (strictly unseen compositions) | **9.321 ± 0.465** | **5.282 ± 0.220** | **0.9260 ± 0.0058** |
| *Hamidieh (2018) — XGBoost (10-fold Row CV)* | *Literature Ref.* | *~9.5* | *—* | *~0.92* |

Row-level splitting introduces **`+0.201` K RMSE** of optimistic leakage bias (`9.120` K vs. `9.321` K) and masks nearly **$4\times$ higher fold-to-fold variance** (`±0.121` K vs. `±0.465` K). Even under strict zero-overlap composition grouping, our tuned XGBoost model surpasses Hamidieh (2018)'s benchmark (`9.321` K vs. `~9.5` K; $R^2 = 0.9260$ vs. `~0.92`).

---

## Section 6: Conclusions & Next Steps for the Final Exam

### Key Conclusions
1. **Winning Model & Statistical Tie:** Under a strictly leak-free **5-Fold Composition-Grouped CV** protocol, **XGBoost Regressor** achieved the lowest RMSE (**`9.413 ± 0.270` K**, $R^2 = 0.9256 \pm 0.0057$; unseen Holdout Test RMSE = **`9.883` K**, MAE = **`5.407` K**, $R^2 = 0.9083$), with **LightGBM** statistically tied (**`9.430 ± 0.236` K** CV; `9.911` K Test). Both GBDTs reduced RMSE by **~46%** over Ridge (`17.406` K CV).
2. **Deep Learning for Tabular Data:** Implementing Gorishniy et al. (2021)'s exact **Pre-Activation Tabular ResNet** with `QuantileTransformer` improved neural validation RMSE by nearly `1.0` K over `StandardScaler` and achieved **`10.039 ± 0.388` K** 5-fold GroupKFold CV (`10.749` K unseen Test, $R^2 = 0.8915$) with natural early stopping across all folds—confirming that well-preprocessed tabular ResNets are strong contenders while GBDTs retain a `~0.6–0.9` K edge.
3. **Methodological Rigor Paid Off:** Enforcing physical non-negativity ($\hat{T}_c \ge 0$ K) eliminated 315 unphysical negative predictions for Ridge (`-0.329` K RMSE); composition-grouped CV exposed `+0.201` K optimism and $4\times$ higher variance hidden by row-level splits; and SHAP resolved multicollinearity distortion in tree gain importance.
4. **Primary Error Regime:** Prediction error rises from `4.76` K RMSE below 10 K to `14.00` K RMSE above 80 K, reflecting irreducible phase/doping variance in unconventional cuprates when predicting from composition alone.

### Concrete Next Steps for the Final Exam
1. **Chemical-Family / Leave-One-Family-Out CV:** Extend composition grouping to elemental-family grouping (e.g., holding out entire cuprate or iron-pnictide families using `unique_m.csv`) to test out-of-family extrapolation.
2. **Model Stacking / Blending:** Combine out-of-fold predictions from XGBoost, LightGBM, and Pre-Activation Tabular ResNet via regularized meta-learning (Ridge/Huber stacking) to leverage GBDT–NN diversity.
3. **Transformer Architectures & Bayesian Tuning:** Benchmark **FT-Transformer** with periodic numerical embeddings (Gorishniy et al., 2021/2022) and automated Optuna search over expanded spaces.
4. **Uncertainty Quantification:** Add conformal prediction intervals or quantile regression to provide calibrated Kelvin error bars alongside point predictions for high-$T_c$ candidate screening.

---

## References

- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16)*, 785–794. https://doi.org/10.1145/2939672.2939785
- Gorishniy, Y., Rubachev, I., Khrulkov, V., & Babenko, A. (2021). Revisiting deep learning models for tabular data. *Advances in Neural Information Processing Systems (NeurIPS)*, 34, 18932–18943. https://doi.org/10.48550/arXiv.2106.11959
- Hamidieh, K. (2018). A data-driven statistical model for predicting the critical temperature of a superconductor. *Computational Materials Science*, 154, 346–354. https://doi.org/10.1016/j.commatsci.2018.07.052
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 3149–3157. https://proceedings.neurips.cc/paper/2017/hash/6449f44a102fde848669bdd9eb6b76fa-Abstract.html
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems (NeurIPS)*, 30, 4765–4774.
- Stanev, V., Oses, C., Kusne, A. G., Rodriguez, E., Paglione, J., Curtarolo, S., & Takeuchi, I. (2018). Machine learning modeling of superconducting critical temperature. *npj Computational Materials*, 4(1), 29. https://doi.org/10.1038/s41524-018-0085-8
