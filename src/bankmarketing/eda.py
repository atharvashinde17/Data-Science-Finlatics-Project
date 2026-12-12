"""Exploratory data analysis: answers the 17 descriptive questions of the brief and saves the figures.

Figures go to reports/figures/, and the numeric answers are returned (and written to reports/eda_summary.json).
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

from . import config  # noqa: E402

PALETTE = {"no": "#9aa5b1", "yes": "#2a9d8f"}
ACCENT = "#2a9d8f"


def _save(fig, outdir: Path, name: str) -> str:
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / name
    fig.tight_layout()
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path.name


def _shares(series: pd.Series) -> dict:
    return {str(k): round(float(v) * 100, 2) for k, v in series.value_counts(normalize=True).items()}


def descriptive_answers(df: pd.DataFrame) -> dict:
    """Numbers behind the 17 descriptive questions (percentages are of all calls)."""
    contacted = df.loc[df["pdays"] != -1, "pdays"]
    return {
        "rows": int(len(df)),
        "1_age": {"mean": round(df["age"].mean(), 1), "median": float(df["age"].median()),
                  "min": int(df["age"].min()), "max": int(df["age"].max()),
                  "share_30_to_50": round(df["age"].between(30, 50).mean() * 100, 1)},
        "2_job_share": _shares(df["job"]),
        "3_marital_share": _shares(df["marital"]),
        "4_education_share": _shares(df["education"]),
        "5_default_share": _shares(df["default"]),
        "6_balance": {"mean": round(df["balance"].mean(), 1), "median": float(df["balance"].median()),
                      "std": round(df["balance"].std(), 1), "share_negative": round((df["balance"] < 0).mean() * 100, 1),
                      "p99": float(df["balance"].quantile(0.99))},
        "7_housing_loan_share": _shares(df["housing"]),
        "8_personal_loan_share": _shares(df["loan"]),
        "9_contact_share": _shares(df["contact"]),
        "10_day_busiest": int(df["day"].mode()[0]),
        "11_month_share": {m: round(float((df["month"] == m).mean() * 100), 2) for m in config.MONTH_ORDER},
        "12_duration_seconds": {"mean": round(df["duration"].mean(), 1), "median": float(df["duration"].median()),
                                "p95": float(df["duration"].quantile(0.95))},
        "13_campaign_contacts": {"mean": round(df["campaign"].mean(), 2), "median": float(df["campaign"].median()),
                                 "max": int(df["campaign"].max()), "share_over_5": round((df["campaign"] > 5).mean() * 100, 1)},
        "14_pdays": {"share_never_contacted": round((df["pdays"] == -1).mean() * 100, 1),
                     "median_days_if_contacted": float(contacted.median()) if len(contacted) else None},
        "15_previous_contacts": {"share_zero": round((df["previous"] == 0).mean() * 100, 1),
                                 "max": int(df["previous"].max())},
        "16_poutcome_share": _shares(df["poutcome"]),
        "17_target": {"subscribed": int(df[config.TARGET].sum()),
                      "rate_percent": round(df[config.TARGET].mean() * 100, 2)},
    }


def subscription_rates(df: pd.DataFrame) -> dict:
    """Subscription rate (%) by segment, for the insight figures and the README."""
    d = df.assign(age_band=pd.cut(df["age"], [0, 25, 35, 45, 55, 65, 120],
                                  labels=["<25", "25-34", "35-44", "45-54", "55-64", "65+"], right=False),
                  balance_quartile=pd.qcut(df["balance"], 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"]),
                  calls_this_campaign=pd.cut(df["campaign"], [0, 1, 2, 3, 5, 10, 100],
                                             labels=["1", "2", "3", "4-5", "6-10", "11+"]))
    out = {}
    for col in ["month", "poutcome", "contact", "job", "age_band", "balance_quartile", "housing", "loan",
                "education", "calls_this_campaign"]:
        rates = d.groupby(col, observed=True)[config.TARGET].agg(["mean", "size"])
        out[col] = {str(k): {"rate": round(float(r["mean"]) * 100, 1), "n": int(r["size"])} for k, r in rates.iterrows()}
    return out


def run(df: pd.DataFrame, outdir: Path = config.FIGURES_DIR, reports_dir: Path = config.REPORTS_DIR) -> dict:
    sns.set_theme(style="whitegrid", font_scale=0.95)
    answers = descriptive_answers(df)
    rates = subscription_rates(df)
    figures = []
    yes_no = df[config.TARGET].map({1: "yes", 0: "no"})

    # 1. target balance
    fig, ax = plt.subplots(figsize=(6, 3.2))
    counts = yes_no.value_counts().reindex(["no", "yes"])
    ax.barh(counts.index, counts.values, color=[PALETTE["no"], PALETTE["yes"]])
    for i, v in enumerate(counts.values):
        ax.text(v, i, f"  {v:,} ({v / len(df):.1%})", va="center")
    ax.set_title("Q17. Did the client subscribe to a term deposit?")
    ax.set_xlim(0, counts.max() * 1.25)
    ax.set_xlabel("Calls")
    figures.append(_save(fig, outdir, "01_target_balance.png"))

    # 2. demographics (Q1-Q4)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    sns.histplot(df["age"], bins=40, ax=axes[0, 0], color=ACCENT)
    axes[0, 0].set_title(f"Q1. Age (median {answers['1_age']['median']:.0f})")
    order = df["job"].value_counts().index
    sns.countplot(y=df["job"], order=order, ax=axes[0, 1], color=ACCENT)
    axes[0, 1].set_title("Q2. Job type")
    sns.countplot(x=df["marital"], order=df["marital"].value_counts().index, ax=axes[1, 0], color=ACCENT)
    axes[1, 0].set_title("Q3. Marital status")
    sns.countplot(x=df["education"], order=["primary", "secondary", "tertiary", "unknown"], ax=axes[1, 1], color=ACCENT)
    axes[1, 1].set_title("Q4. Education")
    figures.append(_save(fig, outdir, "02_demographics.png"))

    # 3. finances (Q5-Q8)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    clipped = df["balance"].clip(df["balance"].quantile(0.01), df["balance"].quantile(0.99))
    sns.histplot(clipped, bins=60, ax=axes[0], color=ACCENT)
    axes[0].set_title(f"Q6. Average yearly balance, € (1st-99th percentile; median {answers['6_balance']['median']:.0f})")
    shares = pd.DataFrame({k: df[k].eq("yes").mean() * 100 for k in ["default", "housing", "loan"]}, index=["yes"]).T
    shares.index = ["Q5. Credit in default", "Q7. Housing loan", "Q8. Personal loan"]
    axes[1].barh(shares.index, shares["yes"], color=ACCENT)
    for i, v in enumerate(shares["yes"]):
        axes[1].text(v, i, f" {v:.1f}%", va="center")
    axes[1].set_xlim(0, 100)
    axes[1].set_title("Share of clients with…")
    figures.append(_save(fig, outdir, "03_finances.png"))

    # 4. campaign (Q9-Q16)
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    sns.countplot(x=df["contact"], order=["cellular", "telephone", "unknown"], ax=axes[0, 0], color=ACCENT)
    axes[0, 0].set_title("Q9. Contact type")
    sns.histplot(df["day"], bins=31, discrete=True, ax=axes[0, 1], color=ACCENT)
    axes[0, 1].set_title("Q10. Day of month of last contact")
    sns.countplot(x=df["month"], order=config.MONTH_ORDER, ax=axes[0, 2], color=ACCENT)
    axes[0, 2].set_title("Q11. Month of last contact")
    axes[0, 2].tick_params(axis="x", rotation=45)
    sns.histplot(df["duration"].clip(upper=df["duration"].quantile(0.99)), bins=60, ax=axes[0, 3], color=ACCENT)
    axes[0, 3].set_title("Q12. Call duration, s (to 99th pct)")
    sns.countplot(x=df["campaign"].clip(upper=10), ax=axes[1, 0], color=ACCENT)
    axes[1, 0].set_title("Q13. Contacts this campaign (10 = 10+)")
    sns.histplot(df.loc[df["pdays"] != -1, "pdays"], bins=40, ax=axes[1, 1], color=ACCENT)
    axes[1, 1].set_title(f"Q14. Days since previous contact\n({answers['14_pdays']['share_never_contacted']}% never contacted)")
    sns.countplot(x=df["previous"].clip(upper=10), ax=axes[1, 2], color=ACCENT)
    axes[1, 2].set_title("Q15. Previous contacts (10 = 10+)")
    sns.countplot(x=df["poutcome"], order=["unknown", "failure", "other", "success"], ax=axes[1, 3], color=ACCENT)
    axes[1, 3].set_title("Q16. Outcome of previous campaign")
    figures.append(_save(fig, outdir, "04_campaign.png"))

    # 5. subscription rate by segment (the business view)
    overall = df[config.TARGET].mean() * 100
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    panels = [("month", "By month of last contact", config.MONTH_ORDER), ("poutcome", "By previous campaign outcome", None),
              ("age_band", "By age", None), ("calls_this_campaign", "By number of calls this campaign", None),
              ("balance_quartile", "By balance quartile", None), ("job", "By job", None)]
    for ax, (col, title, order) in zip(axes.flat, panels):
        r = pd.Series({k: v["rate"] for k, v in rates[col].items()})
        if order:
            r = r.reindex([o for o in order if o in r.index])
        elif col == "job":
            r = r.sort_values()
        (ax.barh if col == "job" else ax.bar)(r.index, r.values, color=ACCENT)
        (ax.axvline if col == "job" else ax.axhline)(overall, color="#e76f51", ls="--", lw=1.2, label=f"overall {overall:.1f}%")
        ax.set_title(f"Subscription rate (%) {title.lower()}")
        ax.legend(loc="best", fontsize=8)
        if col == "month":
            ax.tick_params(axis="x", rotation=45)
    figures.append(_save(fig, outdir, "05_subscription_rates.png"))

    # 6. correlations of numeric features (incl. the target)
    num = df[config.NUMERIC + [config.TARGET]].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(7.5, 6))
    sns.heatmap(num, annot=True, fmt=".2f", cmap="vlag", center=0, ax=ax, cbar_kws={"shrink": 0.8})
    ax.set_title("Spearman correlation of numeric features and the target (y)")
    figures.append(_save(fig, outdir, "06_correlations.png"))

    summary = {"descriptive": answers, "subscription_rates": rates, "figures": figures}
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


__all__ = ["run", "descriptive_answers", "subscription_rates", "np"]
