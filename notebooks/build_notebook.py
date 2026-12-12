"""Builds notebooks/analysis.ipynb (run it, then execute the notebook with nbconvert to fill in the outputs).

    python notebooks/build_notebook.py
    jupyter nbconvert --to notebook --execute --inplace notebooks/analysis.ipynb
"""
from pathlib import Path

import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))  # noqa: E731
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))  # noqa: E731

md("""
# Bank Marketing: who will subscribe to a term deposit?

A Portuguese bank ran phone campaigns to sell term deposits (May 2008 - November 2010). Each row is one client's
last contact; `y` says whether the client subscribed. This notebook walks through the analysis:

1. **Data quality** checks
2. **Exploratory analysis**: the 17 descriptive questions of the brief and subscription rates by segment
3. **Modelling**: a *pre-call* model (only information available before dialling) compared with a benchmark that
   uses the call `duration` (which leaks the outcome)
4. **Business impact**: how many subscribers a campaign reaches when it calls the highest-scored clients first
5. **Robustness and explanation**: temporal backtest and permutation importance

The heavy lifting lives in the `bankmarketing` package (`src/`); `python -m bankmarketing` trains the models and
writes `reports/metrics.json` and the figures shown here.
""")
code("""
import json
from pathlib import Path

import pandas as pd
from IPython.display import Image, Markdown, display

from bankmarketing import config, data, eda

pd.set_option("display.precision", 3)
ROOT = config.ROOT
FIG = ROOT / "reports" / "figures"
metrics = json.loads((ROOT / "reports" / "metrics.json").read_text(encoding="utf-8"))
df = data.load()
df.head()
""")

md("## 1. Data quality")
code("""
raw = data.load_raw()
print(f"rows: {len(raw):,}  columns: {raw.shape[1]}  exact duplicates: {raw.duplicated().sum()}")
print("missing values per column:", int(raw.isna().sum().sum()))
print("'unknown' entries per column:")
print((raw.astype(str) == "unknown").sum()[lambda s: s > 0])
""")
md("""
There are no missing values in the strict sense, but several columns use the label **`unknown`**. It is kept as
its own category rather than imputed: for example `contact = unknown` marks months when the call channel was not
recorded, which is itself informative. `pdays = -1` means *never contacted before* and is turned into a flag.
""")

md("## 2. Exploratory analysis")
code("""
answers = eda.descriptive_answers(df)
d = answers
display(Markdown(f'''
| # | Question | Answer |
|---|---|---|
| 1 | Age distribution | mean {d["1_age"]["mean"]}, median {d["1_age"]["median"]:.0f}, range {d["1_age"]["min"]}-{d["1_age"]["max"]}; {d["1_age"]["share_30_to_50"]}% are 30-50 |
| 2 | Most common jobs | {", ".join(f"{k} {v:.1f}%" for k, v in list(d["2_job_share"].items())[:3])} |
| 3 | Marital status | {", ".join(f"{k} {v:.1f}%" for k, v in d["3_marital_share"].items())} |
| 4 | Education | {", ".join(f"{k} {v:.1f}%" for k, v in d["4_education_share"].items())} |
| 5 | Credit in default | {d["5_default_share"].get("yes", 0):.1f}% |
| 6 | Average yearly balance (€) | median {d["6_balance"]["median"]:.0f}, mean {d["6_balance"]["mean"]:.0f}, {d["6_balance"]["share_negative"]}% negative |
| 7 | Housing loan | {d["7_housing_loan_share"].get("yes", 0):.1f}% |
| 8 | Personal loan | {d["8_personal_loan_share"].get("yes", 0):.1f}% |
| 9 | Contact type | {", ".join(f"{k} {v:.1f}%" for k, v in d["9_contact_share"].items())} |
| 10 | Busiest day of month | day {d["10_day_busiest"]} |
| 11 | Busiest month | {max(d["11_month_share"], key=d["11_month_share"].get)} ({max(d["11_month_share"].values()):.1f}% of calls) |
| 12 | Call duration (s) | median {d["12_duration_seconds"]["median"]:.0f}, 95th percentile {d["12_duration_seconds"]["p95"]:.0f} |
| 13 | Contacts this campaign | median {d["13_campaign_contacts"]["median"]:.0f}, max {d["13_campaign_contacts"]["max"]}; {d["13_campaign_contacts"]["share_over_5"]}% got more than 5 |
| 14 | Days since previous contact | {d["14_pdays"]["share_never_contacted"]}% never contacted before |
| 15 | Previous contacts | {d["15_previous_contacts"]["share_zero"]}% had none |
| 16 | Previous campaign outcome | {", ".join(f"{k} {v:.1f}%" for k, v in d["16_poutcome_share"].items())} |
| 17 | Subscribed (target) | {d["17_target"]["subscribed"]:,} clients = {d["17_target"]["rate_percent"]}% |
'''))
""")
code('display(Image(FIG / "01_target_balance.png"))')
md("Only about **1 in 9** calls ends in a subscription, so accuracy is a misleading metric (always predicting *no* is 88% accurate). The models are judged on ROC-AUC, **PR-AUC** and campaign-level gains instead.")
code('display(Image(FIG / "02_demographics.png")); display(Image(FIG / "03_finances.png")); display(Image(FIG / "04_campaign.png"))')
md("### Where do subscriptions come from?")
code('display(Image(FIG / "05_subscription_rates.png"))')
code("""
rates = eda.subscription_rates(df)
show = lambda col: pd.DataFrame(rates[col]).T.sort_values("rate", ascending=False)
display(show("poutcome")); display(show("month").head(5)); display(show("calls_this_campaign"))
""")
md("""
Key patterns:

- **Previous success is the strongest signal**: clients who subscribed in an earlier campaign subscribe again at a
  very high rate (see `poutcome = success`).
- **Seasonality**: March, September, October and December convert far better than May, the busiest month. The
  bank called most in the month with the worst conversion.
- **Diminishing returns from repeated calls**: the subscription rate falls steadily with every extra call in the
  same campaign.
- **Students and retirees** (the youngest and oldest age bands) and clients with higher balances convert more.
""")
code('display(Image(FIG / "06_correlations.png"))')

md("## 3. Modelling")
md("""
- **Split**: stratified 80/20 train/test split; the test set is used once, at the end.
- **Model selection**: 5-fold stratified cross-validation on the training set for Logistic Regression, Random
  Forest and Gradient Boosting (randomised hyperparameter search, scored by PR-AUC). Class imbalance is handled
  with class weights.
- **Features**: the pre-call model excludes `duration`; feature engineering adds a *contacted before* flag, log
  transforms of skewed counts, a signed log of balance and the calendar quarter, all inside the scikit-learn
  pipeline, so nothing is learned from the test set.
""")
code("""
cv = pd.DataFrame(metrics["cross_validation"]).set_index("model")
test = pd.DataFrame(metrics["test"]).T
cv.join(test.add_prefix("test_"))[["cv_roc_auc", "cv_roc_auc_std", "cv_pr_auc", "cv_pr_auc_std", "test_roc_auc", "test_pr_auc"]]
""")
code('print("selected:", metrics["best_model"]); print("gradient boosting params:", metrics["gradient_boosting_params"])\ndisplay(Image(FIG / "07_roc_pr_curves.png"))')

md("## 4. Business impact")
code("""
b, m = metrics["business"], metrics["best_model_test"]
display(pd.DataFrame(b["gains"]).T.rename(columns={"share_of_subscribers": "share of subscribers reached"}))
print(f"profit-optimal threshold (chosen on training data): {m['threshold']:.2f}")
print(f"  calls {b['model_threshold']['share_called']:.0%} of clients and reaches {b['model_threshold']['share_of_subscribers_reached']:.0%} of subscribers")
print(f"  profit €{b['model_threshold']['profit']:,.0f} vs €{b['call_everyone']['profit']:,.0f} for calling everyone "
      f"(assumed €{b['assumptions']['call_cost']:.0f} per call, €{b['assumptions']['subscription_value']:.0f} per subscription)")
print(f"  precision {m['precision']:.1%}, recall {m['recall']:.1%}")
""")
code('display(Image(FIG / "08_gains_chart.png")); display(Image(FIG / "09_calibration_confusion.png"))')
md("The class-weighted model ranks clients well but its probabilities are inflated (calibration plot). That does not matter for ranking or for a threshold chosen on the training data; if calibrated probabilities were needed (e.g. for revenue forecasts), isotonic calibration would fix it.")

md("## 5. Robustness and explanation")
code("""
print("with the leaky 'duration' feature:", metrics["benchmark_with_duration"])
print("temporal backtest:", metrics["temporal_backtest"])
display(Image(FIG / "10_duration_leakage.png"))
""")
md("""
- **Leakage**: adding `duration` makes the scores look excellent, but the duration of a call is only known after
  the call, and the length of the conversation largely reflects whether the client was interested. It is excluded
  from the deployable model.
- **Temporal backtest**: trained on the earliest 80% of calls and tested on the latest 20%, ranking quality drops
  (ROC-AUC about 0.70 instead of 0.80 on the random split), and the subscription rate in the later period is about
  five times higher (6.7% vs 31.6%). The bank changed how it ran campaigns over time, so a production model would
  need regular retraining, and its threshold would need revisiting, as new data arrives.
""")
code('display(pd.DataFrame(metrics["permutation_importance"])); display(Image(FIG / "11_permutation_importance.png"))')

md("""
## Recommendations

1. **Prioritise by model score**: calling the top-ranked fifth of clients reaches a large share of all subscribers
   (see the gains table) at a fraction of the cost of calling everyone.
2. **Re-contact previous subscribers** first (`poutcome = success`).
3. **Shift effort away from May** towards the months with higher conversion, and test whether this holds when
   volume moves there.
4. **Cap repeated calls**: beyond 3-4 calls in a campaign the conversion rate is very low.
5. **Retrain regularly** and recheck the decision threshold with the bank's real call costs and margins.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = Path(__file__).with_name("analysis.ipynb")
nbf.write(nb, out)
print("wrote", out)
