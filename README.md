# Bank Marketing: Predicting Term-Deposit Subscriptions

[![CI](https://github.com/atharvashinde17/Data-Science-Finlatics-Project/actions/workflows/ci.yml/badge.svg)](https://github.com/atharvashinde17/Data-Science-Finlatics-Project/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.10-F7931E?logo=scikitlearn&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-3.1-150458?logo=pandas&logoColor=white)

Data science project from the **Finlatics Data Science with Python** programme. A Portuguese bank sold term deposits
through phone campaigns, and only **11.7%** of 45,211 calls ended in a subscription. This project analyses who
subscribes and builds a model that tells the bank **whom to call first**.

**Headline result:** calling the **top 20%** of clients ranked by the model reaches **62% of all subscribers**,
3.1 times better than calling at random. At a profit-optimal threshold the campaign earns **€24.5k instead of €7.7k**
on the test set, under illustrative call costs and margins.

![Subscription rate by segment](reports/figures/05_subscription_rates.png)

## Contents

- [The problem](#the-problem) · [Data](#data) · [Approach](#approach) · [Results](#results)
- [Insights and recommendations](#insights-and-recommendations) · [How to run](#how-to-run)
- [Project structure](#project-structure) · [Limitations](#limitations) · [Credits](#credits)

## The problem

Telemarketing is expensive, and most calls fail. Using the client's profile and the campaign history, the bank needs
to:
1. **Understand** which clients and campaign conditions lead to subscriptions (exploratory analysis of 17
   descriptive questions);
2. **Predict** the probability that a client subscribes, **before calling them**;
3. **Decide** how many and which clients to call so that the campaign is as profitable as possible.

## Data

The [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) (Moro, Cortez & Rita, 2014;
CC BY 4.0), the dataset the Finlatics brief calls `Banking_data.csv`. It has 45,211 calls from May 2008 to November
2010, 16 input columns and the target `y`.

| Group | Columns |
|---|---|
| Client | `age`, `job`, `marital`, `education`, `default`, `balance`, `housing`, `loan` |
| Last contact of this campaign | `contact`, `day`, `month`, `duration` |
| Campaign history | `campaign` (calls in this campaign), `pdays` (days since previous campaign, -1 = never), `previous`, `poutcome` |
| Target | `y`: did the client subscribe to a term deposit? |

The data has no missing values, but uses the label `unknown` in several columns. It's kept as its own category
because it carries information: `contact = unknown`, for example, is concentrated in May and June, when the channel
was not recorded. Every load is validated for schema, value domains and sanity rules (`data.py`).

## Approach

1. **Exploratory analysis** ([`eda.py`](src/bankmarketing/eda.py)): the 17 descriptive questions of the brief,
   correlations, and subscription rates by segment.
2. **Preventing leakage**: `duration` (length of the call) predicts the outcome very well, but it's only known
   *after* the call, and a long call usually means the client was interested. The deployable **pre-call model
   excludes it**. A benchmark model includes it to show how much it inflates the scores.
3. **Feature engineering** inside a scikit-learn `Pipeline`, so it's fitted on training data only:
   - a "contacted before" flag (from the `pdays = -1` sentinel);
   - log transforms of skewed counts and a signed log of the balance, which can be negative;
   - the calendar quarter of the last contact;
   - one-hot encoding of the categorical columns.
4. **Models**: Logistic Regression, Random Forest and Histogram Gradient Boosting, all class-weighted for the 12%
   positive rate. Gradient boosting is tuned with a randomised search scored by PR-AUC.
5. **Evaluation**: stratified 80/20 train/test split; model selection with 5-fold cross-validation on the training
   set only. Metrics suited to imbalance: ROC-AUC, **PR-AUC**, cumulative gains and lift (accuracy would be
   misleading, since always saying "no" scores 88%).
6. **Decision threshold**: chosen to maximise campaign profit on **out-of-fold training predictions** (the test set
   is used once, at the end), assuming €5 per call and €50 margin per subscription. Both values can be changed in
   `config.py`.
7. **Robustness and explanation**: a temporal backtest (train on earlier calls, test on later ones) and permutation
   importance.

## Results

**Model selection** (pre-call features; cross-validation on the 36,168 training calls, then the 9,043 test calls):

| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|---|
| **Gradient Boosting** (selected) | **0.798 ± 0.003** | **0.446 ± 0.014** | **0.804** | **0.464** |
| Random Forest | 0.795 ± 0.004 | 0.444 ± 0.015 | 0.806 | 0.457 |
| Logistic Regression | 0.766 ± 0.003 | 0.402 ± 0.006 | 0.772 | 0.412 |

PR-AUC of a random model equals the positive rate, 0.117, so the selected model is about 4 times better than chance
at finding subscribers.

**Business impact** (test set):

| Strategy | Clients called | Subscribers reached | Profit* |
|---|---|---|---|
| Call everyone | 100% | 100% (1,058) | €7,685 |
| **Model, profit-optimal threshold (0.46)** | **26%** | **69% (725)** | **€24,505** |
| Call the model's top 10% / 20% / 30% | 10% / 20% / 30% | 45% / 62% / 72% | |

\*Illustrative: €5 per call, €50 per subscription. At the threshold: precision 30.9% (1 in 3 calls converts, against
1 in 9 when calling at random), recall 68.5%.

| Cumulative gains | Leakage check |
|---|---|
| ![Gains](reports/figures/08_gains_chart.png) | ![Duration leakage](reports/figures/10_duration_leakage.png) |

**Robustness:**
- **Leakage:** adding `duration` raises the test ROC-AUC from 0.804 to **0.932**. That would be a misleading result,
  because the duration of a call is not available before dialling.
- **Temporal backtest:** trained on the earliest 80% of calls and tested on the latest 20%, ROC-AUC drops to
  **0.703**, while the subscription rate jumps from **6.7% to 31.6%**. The bank changed how it ran campaigns over
  time, so a production model would need regular retraining.

![Permutation importance](reports/figures/11_permutation_importance.png)

The most important features are the outcome of the previous campaign, the month, the contact channel and the day of
the last contact. The full tables are in [`reports/results.md`](reports/results.md) and
[`reports/metrics.json`](reports/metrics.json), and the narrative walkthrough is in
[`notebooks/analysis.ipynb`](notebooks/analysis.ipynb), and the full technical documentation (data dictionary,
methodology, code reference) is in [`docs/DOCUMENTATION.md`](docs/DOCUMENTATION.md).

## Insights and recommendations

| Finding (subscription rate) | Recommendation |
|---|---|
| **Previous success:** 64.7% subscribe again (vs 9.2% for clients never contacted before) | Call past subscribers first |
| **Seasonality:** March 52%, September 47%, October 44%, December 47%, but **May only 6.7%**, even though May has 30% of all calls | Move effort out of May and test the stronger months at higher volume |
| **Repeated calls:** 14.6% on the 1st call, 8.6% by calls 4-5, **3.9% after 10+** | Cap calls at about 3-4 per client per campaign |
| **Age and occupation:** students 28.7% and retirees 22.8%; clients 65+ 42%, under 25 26% | Tailor offers to the youngest and oldest segments |
| **Finances:** highest-balance quartile 16.2% vs lowest 7.2%; housing-loan holders 7.7% vs 16.7% | Use balance and loan status in targeting (the model already does) |
| **Contact channel:** mobile 14.9%, landline 13.4%, unrecorded 4.1% | Record the channel; prefer mobile |
| **Model ranking:** top 20% of scores contain 62% of subscribers | Rank every campaign list with the model and set the cut-off from real costs |

## How to run

```bash
git clone https://github.com/atharvashinde17/Data-Science-Finlatics-Project.git
cd Data-Science-Finlatics-Project
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .

python -m bankmarketing            # EDA + training + evaluation: figures, metrics and model (~1.5 min)
pytest -q                          # 10 tests, including an end-to-end run on a sample
```

To score a new client list (same columns, without `y` and `duration`):

```bash
python -m bankmarketing.predict new_clients.csv --out ranked_clients.csv
```

This adds `subscribe_probability`, `priority_rank` and `call` (above the profit-optimal threshold) to each row.

## Project structure

```
src/bankmarketing/
  config.py      paths, column groups, campaign cost assumptions
  data.py        loading (UCI ';' or comma CSV), schema/value validation, cleaning
  eda.py         17 descriptive questions, segment subscription rates, figures
  features.py    FeatureEngineer transformer + preprocessing pipeline
  models.py      candidate models, cross-validation, randomised search
  evaluate.py    metrics, gains/lift, profit-optimal threshold, evaluation figures
  explain.py     permutation importance
  pipeline.py    end-to-end run -> reports/
  predict.py     score and rank new clients
notebooks/analysis.ipynb   narrative walkthrough with all outputs
reports/                   figures/, metrics.json, results.md, eda_summary.json
tests/test_project.py      data validation, features, leakage guard, metrics math, end-to-end
data/bank-full.csv         dataset (CC BY 4.0) · scripts/download_data.py re-downloads it
```

## Limitations

- The data covers one bank from 2008-2010, a period that includes the financial crisis. Conversion rates shifted
  strongly over time (temporal backtest), so these exact numbers would not transfer to another bank or period.
- The profit figures rest on assumed costs and margins; the method, not the euro amounts, is the point.
- The class-weighted model ranks well but its probabilities are inflated (see the calibration plot in
  `reports/figures/09_calibration_confusion.png`). Use isotonic calibration if calibrated probabilities are needed.
- Rows are each client's last contact only, so the effect of a single call cannot be separated from the client's
  overall campaign history.

## Credits

- Dataset: S. Moro, P. Cortez and P. Rita (2014), *A data-driven approach to predict the success of bank
  telemarketing*, Decision Support Systems 62, 22-31. Available from the
  [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/222/bank+marketing) (CC BY 4.0).
- Project brief: Finlatics, Data Science with Python programme.
