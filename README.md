# ActuRisk – Insurance Analytics & Actuarial Intelligence Platform

**ActuRisk** is a modular Python and Streamlit analytics platform built to demonstrate insurance data engineering, actuarial mathematics, risk segmentation, exploratory frequency–severity modelling, and prospective pricing workflows on an illustrative **Indian non-life insurance portfolio** in INR (`₹`).

Live Demo: [https://acturisk.streamlit.app](https://acturisk.streamlit.app)

Explore the live ActuRisk platform to analyse synthetic insurance portfolios, evaluate actuarial KPIs, perform risk segmentation, explore predictive models, and calculate prospective premiums.

**Note:** This project uses synthetic data and is intended for educational and portfolio demonstration purposes.

> **Important Disclaimer:** All policy and claims data in this project are **synthetically generated** (`seed = 42`) for educational and portfolio demonstration purposes. They do **not** represent actual insurer experience, and the predictive models are **educational analytical baselines** rather than validated actuarial pricing tariffs.

<img width="638" height="512" alt="image" src="https://github.com/user-attachments/assets/6599291b-a4a8-44ee-b9e1-9d33cf96f6a4" />


---

## Table of Contents

- [Problem Statement & Project Objectives](#problem-statement--project-objectives)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [Project Architecture](#project-architecture)
- [Folder Structure](#folder-structure)
- [Installation & Setup (Windows & General Python)](#installation--setup-windows--general-python)
- [Launching the Application & Running Tests](#launching-the-application--running-tests)
- [Synthetic Data Generation](#synthetic-data-generation)
- [Actuarial Methodology & Formulas](#actuarial-methodology--formulas)
- [Frequency & Severity Modelling Methodology](#frequency--severity-modelling-methodology)
- [Prospective Pricing Methodology](#prospective-pricing-methodology)
- [Observed Portfolio & Model Evaluation Results](#observed-portfolio--model-evaluation-results)
- [Reporting & Export Functionality](#reporting--export-functionality)
- [Limitations & Assumptions](#limitations--assumptions)
- [Future Improvements](#future-improvements)

---

## Problem Statement & Project Objectives

Non-life insurance portfolios require consistent separation between **historical experience analysis**, **statistical risk estimation**, and **prospective premium rating**. Mixing unweighted averages, leaking target variables into predictive pipelines, or coupling business math to UI code leads to fragile, non-auditable analytics.

**Objectives:**
1. Separate core actuarial, validation, modelling, and reporting logic (`src/acturisk/`) from the Streamlit presentation layer (`app.py`, `src/acturisk/ui/`).
2. Generate a reproducible, domain-consistent synthetic Indian non-life portfolio (`10,000` policies in `₹`) using a Poisson frequency and Gamma individual-claim severity process.
3. Implement exposure-weighted and count-weighted actuarial metrics with safe zero-denominator handling.
4. Build leakage-free exploratory frequency (`PoissonRegressor`) and severity (`GammaRegressor`) baselines with proper train/holdout evaluation.
5. Deliver an interactive, restrained dark-navy financial dashboard with deep-red accents (`#C62828` and `#EF5350`) and downloadable CSV and Markdown actuarial reports.

---

## Key Features

- **Six Interactive Dashboard Modules:**
  1. **Portfolio Overview** — Executive KPIs, Earned Premium vs. Incurred Claims, Policy-Type Exposure Mix, Regional Loss Ratios, and Claim Distribution.
  2. **Claims Analysis** — Filter-responsive frequency/severity KPIs, claims by line and region, box-plot severity distributions, claim-count histograms, and zero-claim vs. claiming cohort comparison.
  3. **Risk Analysis** — One-way segmentation and relativities (`1.00x` portfolio baseline) across Indian regions, policy types, and age bands.
  4. **Premium Calculator** — Interactive prospective quote builder combining baseline model predictions with configurable expense, profit, and risk loadings.
  5. **Predictive Modelling** — Train vs. holdout evaluation (Weighted MAE, Weighted RMSE, Mean Poisson/Gamma Deviance), holdout Actual vs. Predicted Pure Premium, and sample risk profile predictions.
  6. **Actuarial Reports** — Structured portfolio, regional, policy-type, and model evaluation tables with one-click CSV and Markdown report downloads.
- **Strict Data Validation** — Schema checks, missing-value detection, numeric coercion, domain-bound enforcement, and zero-claim consistency checks (`claim_count == 0` $\implies$ `incurred_claim_amount == 0.0`).
- **Comprehensive Unit & UI Test Suite** — 68 automated `pytest` tests covering data generation, validation, actuarial identities, pricing, leakage prevention, exports, and Streamlit `AppTest` navigation/caching.

---

## Technology Stack

- **Language:** Python 3.12+
- **UI & Visualization:** Streamlit, Plotly
- **Data & Numerical Computing:** Pandas, NumPy
- **Predictive Modelling:** Scikit-learn (`Pipeline`, `ColumnTransformer`, `PoissonRegressor`, `GammaRegressor`)
- **Testing:** Pytest (`pytest`, `streamlit.testing.v1.AppTest`)

---

## Project Architecture

ActuRisk follows a strict layered architecture:

1. **Configuration & Assumptions (`src/acturisk/config.py`)**: Centralizes `RANDOM_SEED = 42`, Indian regions, policy-line parameters, validation bounds, and pricing loading defaults.
2. **Data Layer (`src/acturisk/data/`)**: `generator.py` simulates policies and individual claims; `validator.py` enforces schema and actuarial consistency before any downstream calculation.
3. **Actuarial Engine (`src/acturisk/actuarial/`)**: Pure Python/NumPy/Pandas functions with zero UI dependencies—separating historical `metrics.py` and `segmentation.py` from prospective `pricing.py`.
4. **Modelling & Reporting (`src/acturisk/modelling/`, `src/acturisk/reporting/`)**: Independent Scikit-learn frequency/severity pipelines and CSV/Markdown exporters.
5. **Presentation Layer (`app.py`, `src/acturisk/ui/`)**: Thin Streamlit router with `@st.cache_data` (portfolio) and `@st.cache_resource` (trained models), a dark-navy interface with deep-red accents (`#C62828` and `#EF5350`), and modular views.

---

## Folder Structure

```text
.
├── .streamlit/
│   └── config.toml                 # Dark navy & slate Streamlit theme
├── data/
│   └── .gitkeep                    # Placeholder for optional local data exports
├── src/
│   └── acturisk/
│       ├── __init__.py
│       ├── config.py               # Centralized constants, seed, and assumptions
│       ├── actuarial/
│       │   ├── __init__.py
│       │   ├── metrics.py          # Historical observed actuarial formulas
│       │   ├── pricing.py          # Prospective pure/technical/gross pricing
│       │   └── segmentation.py     # Grouped metrics and 1.00x relativities
│       ├── data/
│       │   ├── __init__.py
│       │   ├── generator.py        # 10,000-policy synthetic Indian portfolio
│       │   └── validator.py        # Schema, missing-value, and domain checks
│       ├── modelling/
│       │   ├── __init__.py
│       │   └── predictive.py       # Poisson frequency & Gamma severity baselines
│       ├── reporting/
│       │   ├── __init__.py
│       │   └── exporter.py         # Summary tables, CSV, and Markdown reports
│       └── ui/
│           ├── __init__.py
│           ├── components.py       # KPI cards, formatters, filters, downloaders
│           ├── theme.py            # Custom CSS and Plotly dark theme
│           └── views/
│               ├── __init__.py
│               ├── actuarial_reports.py
│               ├── claims_analysis.py
│               ├── portfolio_overview.py
│               ├── predictive_modelling.py
│               ├── premium_calculator.py
│               └── risk_analysis.py
├── tests/
│   ├── __init__.py
│   ├── test_exporter.py
│   ├── test_generator.py
│   ├── test_metrics.py
│   ├── test_predictive.py
│   ├── test_pricing.py
│   ├── test_segmentation.py
│   ├── test_ui.py
│   └── test_validator.py
├── .gitignore
├── app.py                          # Streamlit entry point
├── pytest.ini                      # Configures pythonpath = src
├── README.md
└── requirements.txt
```

---

## Installation & Setup (Windows & General Python)

### Windows PowerShell

```powershell
# 1. Clone the repository and enter the project directory
git clone <your-repo-url>
cd <your-repo-folder>

# 2. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

> **Windows PowerShell Execution Policy Note:** If `.\.venv\Scripts\Activate.ps1` is blocked by execution policy (`running scripts is disabled on this system`), either run:
> ```powershell
> Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
> ```
> and retry activation, or run commands directly via `.venv\Scripts\python.exe` without activating (e.g., `.venv\Scripts\python.exe -m pip install -r requirements.txt`).

### macOS / Linux

```bash
git clone <your-repo-url>
cd <your-repo-folder>
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

---

## Launching the Application & Running Tests

### Launch the Streamlit Dashboard

```powershell
streamlit run app.py
```

Or explicitly via the virtual environment on Windows:

```powershell
.venv\Scripts\python.exe -m streamlit run app.py
```

### Run the Test Suite

```powershell
pytest -v
```

Or via the virtual environment on Windows:

```powershell
.venv\Scripts\python.exe -m pytest -v
```

---

## Synthetic Data Generation

The generator in [src/acturisk/data/generator.py](src/acturisk/data/generator.py) produces **10,000 synthetic policies** (`seed = 42`) representing an illustrative Indian non-life portfolio across 6 regions (`Maharashtra`, `Karnataka`, `Delhi NCR`, `Tamil Nadu`, `Gujarat`, `West Bengal`) and 4 lines of business (`Motor`, `Health`, `Home`, `Commercial`):

1. **Exposure:** Earned policy-years in `(0.0, 1.0]` (70% full-year `1.0`, 30% pro-rata mid-term exposures).
2. **Claim Counts (Poisson):** For each policy $i$, $\text{claim\_count}_i \sim \text{Poisson}(\lambda_i \cdot \text{exposure}_i)$, where $\lambda_i$ combines base line frequency with regional, age-band, and young-Motor relativities.
3. **Individual Claim Severities (Gamma):** For each policy with $k_i = \text{claim\_count}_i > 0$, $k_i$ individual claims are drawn from $\text{Gamma}(\alpha, \mu_{\text{sev}, i} / \alpha)$ in INR (`₹`) and summed to `incurred_claim_amount`. Policies with `claim_count == 0` strictly receive `incurred_claim_amount = 0.0`.
4. **Earned Premium:** Calibrated structurally from latent pure premium using configurable assumptions (`22%` expense loading, `6%` profit loading, `5%` risk margin) plus mean-`1.0` lognormal underwriting noise (`sigma = 0.12`), so portfolio loss ratios emerge naturally from assumptions rather than hardcoded targets.

---

## Actuarial Methodology & Formulas

ActuRisk strictly separates **historical observed metrics**, **predictive model outputs**, and **prospective premium estimates**:

### 1. Historical Observed Metrics ([src/acturisk/actuarial/metrics.py](src/acturisk/actuarial/metrics.py))

All portfolio and segment aggregations use exposure-weighted and count-weighted totals (with zero denominators handled safely by returning `0.0`):

- **Claim Frequency:**
  $$\text{Claim Frequency} = \frac{\text{Total Claims}}{\text{Total Exposure}}$$
- **Claim Severity:**
  $$\text{Claim Severity} = \frac{\text{Total Incurred Claims}}{\text{Total Number of Claims}}$$
- **Pure Premium (Loss Cost):**
  $$\text{Pure Premium} = \text{Claim Frequency} \times \text{Claim Severity} = \frac{\text{Total Incurred Claims}}{\text{Total Exposure}}$$
- **Loss Ratio:**
  $$\text{Loss Ratio} = \frac{\text{Incurred Claims}}{\text{Earned Premium}}$$
- **Average Premium:**
  $$\text{Average Premium} = \frac{\text{Total Earned Premium}}{\text{Total Exposure}}$$

### 2. Predictive Model Outputs ([src/acturisk/modelling/predictive.py](src/acturisk/modelling/predictive.py))

Estimated expected frequency ($\hat{f}_i$) and expected severity ($\hat{s}_i$) conditioned on rating factors (`age`, `region`, `policy_type`), yielding an exploratory expected pure premium $\hat{p}_i = \hat{f}_i \times \hat{s}_i$.

### 3. Prospective Premium Estimates ([src/acturisk/actuarial/pricing.py](src/acturisk/actuarial/pricing.py))

Forward-looking premium build-up combining expected pure premium with configurable loadings:

- **Technical Premium:**
  $$\text{Technical Premium} = \text{Pure Premium} \times (1 + \text{Risk Margin})$$
- **Gross Premium:**
  $$\text{Gross Premium} = \frac{\text{Technical Premium}}{1 - \text{Expense Loading} - \text{Profit Loading}}$$

---

## Frequency & Severity Modelling Methodology

- **Train/Holdout Split:** Reproducible stratified `80/20` split (`8,000` train / `2,000` holdout, `seed = 42`) performed **before** fitting any scaling or encoding.
- **Leakage Prevention:** Predictors are strictly restricted to `("age", "region", "policy_type")`. Target-leaking fields (`policy_id`, `claim_count`, `incurred_claim_amount`, `earned_premium`) are excluded.
- **Claim Frequency Model:** Scikit-learn `PoissonRegressor` predicting `claim_count / exposure` with `sample_weight=exposure`. This serves as an **educational approximation** to a classical actuarial Poisson GLM with an explicit $\log(\text{exposure})$ offset: while the weighted rate score equations align with an offset GLM, `PoissonRegressor` applies L2 regularization and omits formal actuarial diagnostics (standard errors, p-values, dispersion tests, and interaction selection).
- **Claim Severity Model:** Scikit-learn `GammaRegressor` trained **strictly on claiming policies (`claim_count > 0`)**, predicting average severity (`incurred_claim_amount / claim_count`) with `sample_weight=claim_count`.

---

## Observed Portfolio & Model Evaluation Results

### Synthetic Portfolio Summary (`N = 10,000`, `seed = 42`)

- **Total Exposure:** `8,696.97` policy-years
- **Total Earned Premium:** `₹109,355,831.95`
- **Total Claim Count:** `1,204` (`1,127` claiming policies / `11.27%`)
- **Total Incurred Claims:** `₹77,941,540.91`
- **Observed Claim Frequency:** `0.1384` claims / exposure-year
- **Observed Claim Severity:** `₹64,735.50`
- **Observed Pure Premium:** `₹8,961.92` / exposure-year
- **Observed Loss Ratio:** `71.27%`

### Frequency & Severity Model Evaluation (`80/20` Split)

| Component | Split | Records | Weighted MAE | Weighted RMSE | Deviance | Observed | Predicted |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Frequency (`PoissonRegressor`) | Train | 8,000 | 0.241968 | 0.401778 | 0.581462 | 0.140215 | 0.140262 |
| Frequency (`PoissonRegressor`) | Holdout | 2,000 | 0.236328 | 0.384385 | 0.565881 | 0.131354 | 0.140593 |
| Severity (`GammaRegressor`, claims > 0) | Train | 914 | ₹35,331.07 | ₹53,564.76 | 0.524646 | ₹64,900.04 | ₹64,580.83 |
| Severity (`GammaRegressor`, claims > 0) | Holdout | 213 | ₹37,041.35 | ₹56,484.94 | 0.590215 | ₹64,034.96 | ₹65,260.02 |

### Holdout Aggregate Pure Premium Comparison

- **Actual Holdout Pure Premium:** `₹8,411.26`
- **Predicted Holdout Pure Premium:** `₹9,050.04` (`+7.59%` aggregate difference)

**Segment-Level Limitations:** In the `2,000`-policy holdout set, individual segments have smaller claim counts (e.g., `Home` has `341` holdout policies and `Commercial` has `233`), so segment-level actual vs. predicted pure premium differences (`-22.02%` for `Home` to `+15.86%` for `Commercial`) reflect finite-sample Gamma claim volatility rather than model bias.

---

## Reporting & Export Functionality

The **Actuarial Reports** module ([src/acturisk/reporting/exporter.py](src/acturisk/reporting/exporter.py)) generates and exports:
- Portfolio Summary (`CSV`)
- Regional Segmentation Report (`CSV`)
- Policy-Type Segmentation Report (`CSV`)
- Model Evaluation Report (`CSV`)
- Holdout Actual vs. Predicted Comparison (`CSV`)
- Full Actuarial Portfolio & Intelligence Report (`Markdown`)

---

## Limitations & Assumptions

- **Synthetic Data:** Illustrative synthetic Indian non-life dataset; does not represent actual insurer experience.
- **Cross-Sectional Scope:** Single-year portfolio view without multi-year renewals or policy lifecycle history.
- **No Claims Development / IBNR:** Does not include loss-development triangles or Incurred But Not Reported (IBNR) reserving.
- **No Inflation or Catastrophe Modelling:** Assumes stationary claim costs without medical/repair inflation or correlated catastrophe events.
- **No Credibility Theory:** Segment relativities and predictions do not apply Bühlmann–Straub credibility weighting.
- **No Formal GLM Inference:** Baseline Scikit-learn models do not provide parameter standard errors, p-values, or dispersion diagnostics.
- **No Production Validation or Approval:** Not validated for production pricing and carries no regulatory or underwriting approval.

---

## Future Improvements

- Add `statsmodels` Poisson/Gamma GLM diagnostics (deviance residuals, coefficient p-values, and confidence intervals).
- Incorporate Bühlmann–Straub credibility weighting for low-volume segments.
- Support user-uploaded CSV portfolios with interactive quarantine review for invalid records.
- Add multi-year claims development triangles (Chain-Ladder / Bornhuetter–Ferguson reserving module).
