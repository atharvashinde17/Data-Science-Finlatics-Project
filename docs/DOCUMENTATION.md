# Technical documentation

This document describes the data, the methodology, the code and the results of the project in detail. For a short
overview, see the [README](../README.md); for the narrative analysis with outputs, see
[`notebooks/analysis.ipynb`](../notebooks/analysis.ipynb).

## Contents

1. [Business context and objectives](#1-business-context-and-objectives)
2. [Dataset](#2-dataset)
3. [Data quality and cleaning](#3-data-quality-and-cleaning)
4. [Exploratory analysis](#4-exploratory-analysis)
5. [Feature engineering](#5-feature-engineering)
6. [Modelling methodology](#6-modelling-methodology)
7. [Evaluation and results](#7-evaluation-and-results)
8. [Business translation](#8-business-translation)
9. [Robustness checks](#9-robustness-checks)
10. [Code reference](#10-code-reference)
11. [Reproducibility](#11-reproducibility)
12. [Limitations and future work](#12-limitations-and-future-work)

---

## 1. Business context and objectives

A Portuguese retail bank marketed **term deposits** (money locked in for a fixed period at a fixed interest rate)
through outbound phone campaigns between May 2008 and November 2010. Each call costs agent time, and most calls
fail: only 11.7% of contacts ended in a subscription.

| Objective | Question | Deliverable |
|---|---|---|
| Describe | Who are the clients, and how were the campaigns run? | 17 descriptive answers, figures 01-04 |
| Explain | Which clients and conditions lead to subscriptions? | Segment subscription rates (figure 05), correlations (06), permutation importance (11) |
| Predict | How likely is each client to subscribe **before they are called**? | Pre-call model (gradient boosting, ROC-AUC 0.804) |
| Decide | Whom should the bank call, and how many? | Gains chart (08), profit-optimal threshold, scoring CLI |

## 2. Dataset

Source: [UCI Machine Learning Repository, Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing),
file `bank-full.csv` (45,211 rows, 17 columns, `;`-separated). The Finlatics brief distributes the same data as
`Banking_data.csv`; the loader accepts both formats. Licence: CC BY 4.0. Reference: S. Moro, P. Cortez, P. Rita,
*A data-driven approach to predict the success of bank telemarketing*, Decision Support Systems 62 (2014) 22-31.

Rows are ordered by date, from May 2008 to November 2010. Each row is the **last contact** of one client in the
campaign.

### Data dictionary

| Column | Type | Meaning | Values / range |
|---|---|---|---|
| `age` | int | Client age | 18-95 |
| `job` | category | Type of job | 12 values incl. `unknown` |
| `marital` | category | Marital status (`divorced` includes widowed) | married, single, divorced |
| `education` | category | Highest education | primary, secondary, tertiary, unknown |
| `default` | yes/no | Has credit in default | 1.8% yes |
| `balance` | int (€) | Average yearly balance | -8,019 to 102,127; median 448 |
| `housing` | yes/no | Has a housing loan | 55.6% yes |
| `loan` | yes/no | Has a personal loan | 16.0% yes |
| `contact` | category | Channel of the last contact | cellular, telephone, unknown |
| `day` | int | Day of month of the last contact | 1-31 |
| `month` | category | Month of the last contact | jan-dec |
| `duration` | int (s) | Duration of the last call. **Leaky**: known only after the call | 0-4,918 |
| `campaign` | int | Number of contacts in this campaign, including the last | 1-63 |
| `pdays` | int | Days since the client was contacted in a previous campaign; -1 = never | -1, 1-871 |
| `previous` | int | Number of contacts before this campaign | 0-275 |
| `poutcome` | category | Outcome of the previous campaign | success, failure, other, unknown |
| `y` | yes/no | **Target**: subscribed to a term deposit | 11.7% yes |

## 3. Data quality and cleaning

Implemented in `src/bankmarketing/data.py`.

**Validation (`validate`)**: every load is checked, and a `DataValidationError` explains the first problem found.
- All 17 expected columns are present; the numeric columns are numeric.
- Every categorical column contains only the documented values; for example, a misspelt month is rejected.
- Sanity rules: age 17-100, day 1-31, no negative durations or contact counts, at least 1 contact in the campaign.

**Findings**:
- **No missing values** (NaN) and no exact duplicate rows.
- The label **`unknown`** appears in `job` (0.6%), `education` (4.1%), `contact` (28.8%) and `poutcome` (81.7%). It is
  not missing at random:
  - `contact = unknown` is concentrated in May and June (58% and 85% of those months' calls), periods when the
    channel was not recorded;
  - `poutcome = unknown` almost always means the client was never contacted in a previous campaign.

  It is therefore kept as its own category instead of being imputed.
- `pdays = -1` is a sentinel ("never contacted"), not a real number of days. Treating it as -1 days would mislead
  linear models, so feature engineering converts it into a flag (section 5).
- `balance` is heavily right-skewed: 8.3% of balances are negative, the 99th percentile is €13,165 and the maximum
  is €102,127. A signed log transform is applied.

**Cleaning (`clean`)**: trims and lower-cases text, drops exact duplicates (there are none) and encodes `y` as 1/0.
Row order is preserved, so the temporal backtest can split by date.

## 4. Exploratory analysis

Implemented in `src/bankmarketing/eda.py`; the numbers are written to `reports/eda_summary.json`.

### 4.1 The 17 descriptive questions

| # | Question | Answer |
|---|---|---|
| 1 | Age distribution | Mean 40.9, median 39, range 18-95; 67.9% are 30-50 |
| 2 | Job types | blue-collar 21.5%, management 20.9%, technician 16.8%, admin. 11.4%, services 9.2%, retired 5.0%, others below 3.5% |
| 3 | Marital status | married 60.2%, single 28.3%, divorced 11.5% |
| 4 | Education | secondary 51.3%, tertiary 29.4%, primary 15.2%, unknown 4.1% |
| 5 | Credit in default | 1.8% |
| 6 | Average yearly balance | Median €448, mean €1,362, std €3,045; 8.3% negative |
| 7 | Housing loan | 55.6% |
| 8 | Personal loan | 16.0% |
| 9 | Contact channel | cellular 64.8%, unknown 28.8%, telephone 6.4% |
| 10 | Day of month | Busiest: day 20; busy on days 5-8 and 17-21, quiet on the 1st, 10th, 22nd-25th and 31st |
| 11 | Month | May 30.5%, July 15.3%, August 13.8%, June 11.8%; March, September, October and December under 2% each |
| 12 | Call duration | Median 180 s, mean 258 s, 95th percentile 751 s |
| 13 | Contacts this campaign | Median 2, mean 2.8, max 63; 9.6% received more than 5 calls |
| 14 | Days since previous contact | 81.7% never contacted before; median 194 days for the others |
| 15 | Previous contacts | 81.7% had none; max 275 |
| 16 | Previous campaign outcome | unknown 81.8%, failure 10.8%, other 4.1%, success 3.3% |
| 17 | Target | 5,289 of 45,211 clients subscribed (11.7%) |

### 4.2 Subscription rate by segment

The overall rate is 11.7%.

| Segment | Highest | Lowest |
|---|---|---|
| Previous outcome | success **64.7%** | unknown 9.2% |
| Month | March **52.0%**, December 46.7%, September 46.5%, October 43.8% | May **6.7%** (the busiest month) |
| Calls this campaign | 1 call **14.6%** | 11+ calls **3.9%** (steady decline) |
| Age band | 65+ **42.1%**, under 25 25.6% | 45-54 9.3% |
| Job | student **28.7%**, retired 22.8% | blue-collar 7.3% |
| Balance quartile | highest **16.2%** | lowest 7.2% |
| Housing loan | no 16.7% | yes 7.7% |
| Personal loan | no 12.7% | yes 6.7% |
| Contact | cellular 14.9%, telephone 13.4% | unknown 4.1% |

The months with the highest conversion had very few calls (about 1% of volume each). Part of their high rate may be
selection: calling fewer, better-chosen clients. A shift of volume into those months should be tested, not assumed.

### 4.3 Correlations

Spearman correlations (figure 06):
- among the numeric inputs, `pdays` and `previous` are strongly related (both describe previous campaigns);
- `duration` has by far the strongest correlation with `y`, the first sign of leakage;
- the other numeric features correlate only weakly with `y`, so the signal is mainly in the categorical features and
  their combinations.

## 5. Feature engineering

Implemented in `src/bankmarketing/features.py`. Everything runs inside a scikit-learn `Pipeline`, so every learned
quantity (medians, scaling parameters, categories) comes from the training folds only.

`FeatureEngineer` (stateless, so it cannot leak) adds:

| Feature | Definition | Why |
|---|---|---|
| `was_contacted_before` | `pdays != -1` | Turns the -1 sentinel into an explicit flag |
| `days_since_contact` | `pdays`, with -1 replaced by 0 | A usable numeric value; the flag carries the "never" meaning |
| `log_campaign`, `log_previous` | `log1p(x)` | Compresses long right tails (up to 63 and 275) |
| `log_balance` | `sign(x) * log1p(abs(x))` | Handles negative balances and the €100k tail |
| `quarter` | calendar quarter of `month` | Coarser seasonality signal, more robust than 12 months |

It then drops the raw `pdays`, `campaign`, `previous` and `balance`. The `ColumnTransformer`:
- **numeric** columns: median imputation, plus standard scaling for the linear model only (trees do not need it);
- **categorical** columns: constant imputation, then one-hot encoding with `handle_unknown="ignore"`, so a category
  never seen in training cannot crash scoring.

The pre-call model input has **55 columns**.

## 6. Modelling methodology

Implemented in `src/bankmarketing/models.py` and `pipeline.py`.

### 6.1 Leakage control: two feature sets

- **Pre-call (deployable)**: all inputs except `duration`. These are the only inputs available when deciding whom
  to call.
- **Benchmark**: includes `duration`. It shows how much a leaky feature inflates the scores (section 9.1). The
  original dataset paper also notes that `duration` should be dropped for a realistic predictive model.

### 6.2 Data splits

- A **stratified 80/20 split** (`random_state=42`): 36,168 training rows and 9,043 test rows, both with an 11.7%
  positive rate. The test set is used exactly once, for the final scores.
- **Model selection** uses 5-fold stratified cross-validation inside the training set.
- A **temporal backtest** trains on the first 80% of rows in date order and tests on the last 20% (section 9.2).

### 6.3 Candidate models

| Model | Setup | Role |
|---|---|---|
| Logistic Regression | `class_weight="balanced"`, scaled inputs | Interpretable linear baseline |
| Random Forest | 400 trees, `min_samples_leaf=5`, `class_weight="balanced_subsample"` | Strong non-linear baseline |
| Histogram Gradient Boosting | `class_weight="balanced"`, tuned | Usually best on tabular data; fast |

**Class imbalance** (11.7% positives) is handled with class weights rather than resampling. The data is kept intact,
errors on the rare class get more weight, and the operating point is set separately by the threshold (section 8).

### 6.4 Hyperparameter tuning

`RandomizedSearchCV` runs 25 candidates × 3-fold stratified CV, **scored by average precision (PR-AUC)**, over:
- `learning_rate` ∈ {0.03, 0.05, 0.08, 0.12};
- `max_iter` ∈ {200, 300, 500};
- `max_leaf_nodes` ∈ {15, 31, 63};
- `min_samples_leaf` ∈ {20, 50, 100};
- `l2_regularization` ∈ {0, 0.1, 1}.

Selected: learning rate 0.05, 200 iterations, 15 leaves, min 100 samples per leaf, L2 0.1. That is a fairly
small, strongly regularised model, which suits a noisy target.

### 6.5 Selection criterion

The model with the highest **cross-validated PR-AUC** is selected. PR-AUC focuses on how well the positive class
is found, which is what a campaign cares about. ROC-AUC is reported too, but it can look good on imbalanced data even
when precision is poor.

## 7. Evaluation and results

### 7.1 Metrics used

| Metric | Meaning | Random baseline |
|---|---|---|
| ROC-AUC | Probability that a random subscriber is scored above a random non-subscriber | 0.5 |
| PR-AUC (average precision) | Average precision over all recall levels; sensitive to the rare class | 0.117 (the positive rate) |
| Precision / recall / F1 | At the chosen threshold | n/a |
| Brier score | Mean squared error of the probabilities (lower is better) | n/a |
| Cumulative gains / lift | Share of subscribers reached by calling the top x% of clients | x% / 1.0 |

### 7.2 Results (pre-call features)

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|
| **Gradient Boosting** | **0.798 ± 0.003** | **0.446 ± 0.014** | **0.804** | **0.464** |
| Random Forest | 0.795 ± 0.004 | 0.444 ± 0.015 | 0.806 | 0.457 |
| Logistic Regression | 0.766 ± 0.003 | 0.402 ± 0.006 | 0.772 | 0.412 |

- The two tree ensembles are statistically tied (their difference is within one standard deviation). Gradient boosting
  was selected on CV PR-AUC, and it trains about 3 times faster.
- Logistic regression is clearly behind (about 0.03 ROC-AUC and 0.04 PR-AUC), which shows that interactions
  matter, e.g. month × contact channel.
- The CV and test scores agree closely, so there is no sign of overfitting to the validation folds.

**At the profit-optimal threshold of 0.46** (test set):
- confusion matrix: TN 6,361, FP 1,624, FN 333, **TP 725**;
- precision **30.9%**, recall **68.5%**, F1 0.426, Brier score 0.159.

## 8. Business translation

Implemented in `evaluate.py`.

**Cumulative gains** (test set, clients sorted by model score):

| Call the top… | Share of all subscribers reached | Lift |
|---|---|---|
| 10% | 45.0% | 4.5× |
| 20% | 62.5% | 3.1× |
| 30% | 71.8% | 2.4× |
| 50% | 83.7% | 1.7× |

**Profit-optimal threshold.** Expected profit = €50 per subscription reached − €5 per call. These are illustrative
assumptions, set in `config.CALL_COST` and `config.SUBSCRIPTION_VALUE`. The threshold that maximises profit is
found on **out-of-fold predictions for the training set** (`cross_val_predict`), so the test set does not influence
it. Applied to the test set:

| Strategy | Calls | Subscribers reached | Profit |
|---|---|---|---|
| Call everyone | 9,043 (100%) | 1,058 (100%) | €7,685 |
| **Call above threshold 0.46** | **2,349 (26%)** | **725 (68.5%)** | **€24,505** |

A cheaper channel or a higher margin per deposit lowers the optimal threshold, so more people get called. The
function `best_profit_threshold` recomputes it for any cost and value.

**Calibration.** Class weighting inflates the predicted probabilities: the model is over-confident in the
calibration plot (figure 09). Ranking and threshold decisions are not affected, because the threshold is chosen
on the same model's scores. If the bank needs true probabilities (e.g. for revenue forecasting),
`CalibratedClassifierCV(method="isotonic")` would fix this.

## 9. Robustness checks

### 9.1 Leakage benchmark

The same model and settings, with `duration` added: test ROC-AUC rises from 0.804 to **0.932** and PR-AUC from 0.464
to **0.625**. The jump comes almost entirely from information that does not exist before the call: a 0-second call
always means "no", and long calls happen when the client is interested. Reporting the benchmark score as the model's
performance would overstate what the bank can achieve.

### 9.2 Temporal backtest

Training on the earliest 80% of calls and testing on the latest 20%: ROC-AUC **0.703**, PR-AUC 0.527. The
subscription rate is **6.7%** in the training period and **31.6%** in the test period.
- PR-AUC is higher simply because positives are much more common in the test period.
- ROC-AUC, which does not depend on the base rate, drops from 0.80 to 0.70: the relationships themselves shifted. The
  later period had fewer, more targeted calls and different months and channels.
- For deployment, the model would need retraining on recent data, the threshold revisiting, and monitoring for drift.

### 9.3 Permutation importance

Drop in test PR-AUC when one original column is shuffled. The engineered and one-hot columns of that feature are
shuffled together, because the whole pipeline is permuted.

| Feature | Importance (PR-AUC drop) |
|---|---|
| `poutcome` | 0.146 ± 0.003 |
| `month` | 0.103 ± 0.003 |
| `contact` | 0.075 ± 0.003 |
| `day` | 0.048 ± 0.004 |
| `pdays` | 0.023 ± 0.001 |
| `housing` | 0.018 ± 0.003 |
| `age` | 0.008 ± 0.002 |
| `campaign` | 0.008 ± 0.002 |

`job`, `loan` and `default` add almost nothing once the other features are known: their information overlaps
with age, balance and the loan flags.

## 10. Code reference

| Module | Main functions | Notes |
|---|---|---|
| `config.py` | constants | Paths, column groups, allowed values, `LEAKY`, campaign costs, `RANDOM_STATE=42` |
| `data.py` | `load_raw`, `validate`, `clean`, `load`, `split_features_target` | Detects `;` or `,` separators; `DataValidationError` |
| `eda.py` | `descriptive_answers`, `subscription_rates`, `run` | Writes figures 01-06 and `eda_summary.json` |
| `features.py` | `FeatureEngineer`, `build_preprocessor(include_leaky, scale)` | Pipeline: engineer → impute → scale/one-hot |
| `models.py` | `candidates`, `tune_gradient_boosting`, `cross_validate_models`, `Settings` | `Settings.quick()` for tests and CI |
| `evaluate.py` | `classification_metrics`, `campaign_profit`, `best_profit_threshold`, `gains`, `plot_*` | Figures 07-11 |
| `explain.py` | `permutation_importances` | On original columns, scored by PR-AUC |
| `pipeline.py` | `run`, `results_markdown` | Writes `metrics.json`, `results.md`, `models/model.joblib` |
| `predict.py` | `score`, CLI | Adds `subscribe_probability`, `priority_rank`, `call` |

**Command line:**

```bash
python -m bankmarketing [--data path/to.csv] [--quick]
python -m bankmarketing.predict clients.csv [--model models/model.joblib] [--out ranked_clients.csv]
```

**Tests** (`tests/test_project.py`, 10 tests):
- **data:** loading and validation; comma-separated copies (`Banking_data.csv`) are accepted; bad data is rejected
  (missing column, unknown category, impossible value);
- **features:** feature-engineering correctness; the guard that keeps `duration` and `y` out of the pre-call
  features; the preprocessor output is finite; unseen categories don't break prediction;
- **models and metrics:** every model learns signal (ROC-AUC > 0.68 on a sample); gains and profit arithmetic on a
  hand-checked example;
- **end to end:** a quick run of the whole pipeline (11 figures, metrics, model, scoring), which must never overwrite
  the real reports.

## 11. Reproducibility

- Fixed seeds (`RANDOM_STATE = 42`) for splits, cross-validation folds, the random search and the models.
- Exact library versions in `requirements.txt` (pandas 3.1.2, numpy 2.5.5, scikit-learn 1.10.0, matplotlib 3.11.2,
  seaborn 0.13.2).
- `python -m bankmarketing` regenerates every figure and number in `reports/` in about 1.5 minutes on a laptop CPU.
- GitHub Actions runs the tests and a quick pipeline on every push.

## 12. Limitations and future work

**Limitations**
- One bank, 2008-2010 (including the financial crisis); strong temporal drift (section 9.2).
- Profit numbers depend on assumed costs and margins.
- Each row is a client's last contact, so the data cannot tell how much one extra call changes the outcome. That
  would require uplift modelling with randomised call assignment.
- Months with very few calls (March, September, October, December) show high rates that may partly reflect selection.

**Future work**
- Probability calibration (isotonic) and calibration monitoring.
- Time-aware validation (rolling-origin backtests) and periodic retraining.
- SHAP values for per-client explanations.
- Cost-sensitive learning with the bank's real costs and margins; uplift modelling if experimental data is available.
- The extended UCI dataset (`bank-additional-full.csv`) adds macro-economic indicators (Euribor rate, employment
  variation), which are known to explain much of the drift.
