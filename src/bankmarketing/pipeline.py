"""End-to-end pipeline: load -> EDA -> model selection -> evaluation -> explanation -> reports.

    python -m bankmarketing            # full run (a few minutes)
    python -m bankmarketing --quick    # small sample and budget (tests / CI)
"""
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from . import config, data, eda, evaluate, explain
from .models import Settings, candidates, cross_validate_models, tune_gradient_boosting


def _round(obj, digits=4):
    if isinstance(obj, dict):
        return {k: _round(v, digits) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_round(v, digits) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return round(float(obj), digits)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def run(data_path: Path = config.DATA_PATH, quick: bool = False, figures_dir: Path = config.FIGURES_DIR,
        reports_dir: Path = config.REPORTS_DIR, models_dir: Path = config.MODELS_DIR, log=print) -> dict:
    t0 = time.time()
    settings = Settings.quick() if quick else Settings()
    df = data.load(data_path)
    if quick:
        df = df.sample(min(8000, len(df)), random_state=config.RANDOM_STATE).sort_index().reset_index(drop=True)
    log(f"data: {len(df):,} calls, {df[config.TARGET].mean():.1%} subscribed")

    eda_summary = eda.run(df, figures_dir, reports_dir)
    log("EDA figures written")

    # ---- pre-call model selection (no `duration`) -------------------------------------------------------
    X, y = data.split_features_target(df, include_leaky=False)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=config.TEST_SIZE, stratify=y,
                                              random_state=config.RANDOM_STATE)
    models = candidates(include_leaky=False, settings=settings)
    models["Gradient Boosting"], gb_params = tune_gradient_boosting(models["Gradient Boosting"], X_tr, y_tr, settings)
    log(f"tuned gradient boosting: {gb_params}")
    cv_table = cross_validate_models(models, X_tr, y_tr, settings)
    best_name = cv_table.iloc[0]["model"]
    log("cross-validation (train):\n" + cv_table.round(4).to_string(index=False))

    # decision threshold from out-of-fold predictions on the training data (the test set stays untouched)
    oof = cross_val_predict(clone(models[best_name]), X_tr, y_tr, method="predict_proba",
                            cv=StratifiedKFold(settings.cv_folds, shuffle=True, random_state=config.RANDOM_STATE))[:, 1]
    threshold = evaluate.best_profit_threshold(y_tr, oof)

    test_probas = {}
    for name, pipe in models.items():
        pipe.fit(X_tr, y_tr)
        test_probas[name] = pipe.predict_proba(X_te)[:, 1]
    best = models[best_name]
    p = test_probas[best_name]
    test = {name: {"roc_auc": evaluate.roc_auc_score(y_te, q), "pr_auc": evaluate.average_precision_score(y_te, q)}
            for name, q in test_probas.items()}
    best_metrics = evaluate.classification_metrics(y_te, p, threshold)
    business = {
        "model_threshold": evaluate.campaign_profit(y_te, p, threshold),
        "call_everyone": evaluate.campaign_profit(y_te, p, 0.0),
        "gains": evaluate.gains(y_te, p),
        "assumptions": {"call_cost": config.CALL_COST, "subscription_value": config.SUBSCRIPTION_VALUE},
    }
    log(f"best: {best_name}, test ROC-AUC {best_metrics['roc_auc']:.3f}, PR-AUC {best_metrics['pr_auc']:.3f}")

    # ---- benchmark with the leaky `duration` feature (same model family and settings) -------------------
    Xd, yd = data.split_features_target(df, include_leaky=True)
    Xd_tr, Xd_te, yd_tr, yd_te = train_test_split(Xd, yd, test_size=config.TEST_SIZE, stratify=yd,
                                                  random_state=config.RANDOM_STATE)
    bench = candidates(include_leaky=True, settings=settings)[best_name]
    if best_name == "Gradient Boosting":
        bench.set_params(**{f"model__{k}": v for k, v in gb_params.items()})
    bench.fit(Xd_tr, yd_tr)
    pb = bench.predict_proba(Xd_te)[:, 1]
    benchmark = {"roc_auc": evaluate.roc_auc_score(yd_te, pb), "pr_auc": evaluate.average_precision_score(yd_te, pb)}

    # ---- temporal backtest: rows are in date order (May 2008 - Nov 2010) --------------------------------
    cut = int(len(X) * (1 - config.TEST_SIZE))
    temporal_model = clone(best).fit(X.iloc[:cut], y.iloc[:cut])
    pt = temporal_model.predict_proba(X.iloc[cut:])[:, 1]
    temporal = {"roc_auc": evaluate.roc_auc_score(y.iloc[cut:], pt),
                "pr_auc": evaluate.average_precision_score(y.iloc[cut:], pt),
                "train_positive_rate": float(y.iloc[:cut].mean()), "test_positive_rate": float(y.iloc[cut:].mean())}

    importance = explain.permutation_importances(best, X_te, y_te, repeats=2 if quick else 5)

    figures = list(eda_summary["figures"]) + [
        evaluate.plot_roc_pr(y_te, test_probas, figures_dir),
        evaluate.plot_gains(y_te, p, figures_dir, best_name),
        evaluate.plot_calibration_confusion(y_te, p, threshold, figures_dir),
        evaluate.plot_leakage(best_metrics, benchmark, figures_dir),
        evaluate.plot_importance(importance, figures_dir),
    ]

    models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": best, "model_name": best_name, "threshold": threshold, "features": list(X.columns)},
                models_dir / "model.joblib")

    results = _round({
        "data": {"rows": len(df), "positive_rate": float(df[config.TARGET].mean()), "train_rows": len(X_tr),
                 "test_rows": len(X_te), "quick_mode": quick},
        "cross_validation": cv_table.to_dict(orient="records"),
        "gradient_boosting_params": gb_params,
        "best_model": best_name,
        "test": test,
        "best_model_test": best_metrics,
        "business": business,
        "benchmark_with_duration": benchmark,
        "temporal_backtest": temporal,
        "permutation_importance": importance.head(10).to_dict(orient="records"),
        "figures": figures,
        "runtime_seconds": time.time() - t0,
    })
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (reports_dir / "results.md").write_text(results_markdown(results), encoding="utf-8")
    log(f"done in {results['runtime_seconds']:.0f} s -> {reports_dir}")
    return results


def results_markdown(r: dict) -> str:
    """A readable summary of metrics.json (regenerated on every run)."""
    cv = pd.DataFrame(r["cross_validation"])
    lines = ["# Results", "", f"Generated by `python -m bankmarketing`. Data: {r['data']['rows']:,} calls, "
             f"{r['data']['positive_rate']:.1%} subscribed; stratified {r['data']['train_rows']:,} / "
             f"{r['data']['test_rows']:,} train/test split.", "",
             "## Model selection (5-fold cross-validation on the training set, pre-call features)", "",
             "| Model | CV ROC-AUC | CV PR-AUC | Test ROC-AUC | Test PR-AUC |", "|---|---|---|---|---|"]
    for _, row in cv.iterrows():
        t = r["test"][row["model"]]
        lines.append(f"| {row['model']} | {row['cv_roc_auc']:.3f} ± {row['cv_roc_auc_std']:.3f} | "
                     f"{row['cv_pr_auc']:.3f} ± {row['cv_pr_auc_std']:.3f} | {t['roc_auc']:.3f} | {t['pr_auc']:.3f} |")
    b, m = r["business"], r["best_model_test"]
    g = b["gains"]
    lines += ["", f"Selected model: **{r['best_model']}** (highest CV PR-AUC).", "",
              "## Business impact (test set)", "",
              f"- Calling the top 20% of clients ranked by the model reaches **{g['top_20pct']['share_of_subscribers']:.0%}** "
              f"of all subscribers (lift {g['top_20pct']['lift']:.1f}x); the top 30% reaches "
              f"{g['top_30pct']['share_of_subscribers']:.0%}.",
              f"- Profit-optimal threshold {m['threshold']:.2f} (chosen on training data): calls "
              f"{b['model_threshold']['share_called']:.0%} of clients, reaches "
              f"{b['model_threshold']['share_of_subscribers_reached']:.0%} of subscribers; profit "
              f"€{b['model_threshold']['profit']:,.0f} vs €{b['call_everyone']['profit']:,.0f} for calling everyone "
              f"(assuming €{b['assumptions']['call_cost']:.0f} per call, €{b['assumptions']['subscription_value']:.0f} per subscription).",
              f"- At that threshold: precision {m['precision']:.1%}, recall {m['recall']:.1%}, F1 {m['f1']:.3f}.", "",
              "## Robustness", "",
              f"- With the leaky `duration` feature: ROC-AUC {r['benchmark_with_duration']['roc_auc']:.3f}, PR-AUC "
              f"{r['benchmark_with_duration']['pr_auc']:.3f} (not usable before a call).",
              f"- Temporal backtest (train on the first 80% of calls by date, test on the last 20%): ROC-AUC "
              f"{r['temporal_backtest']['roc_auc']:.3f}, PR-AUC {r['temporal_backtest']['pr_auc']:.3f}; the subscription "
              f"rate rises from {r['temporal_backtest']['train_positive_rate']:.1%} to "
              f"{r['temporal_backtest']['test_positive_rate']:.1%}: the way campaigns were run changed over time, ranking quality "
              f"drops compared with the random split, and a production model would need regular retraining.",
              "", "## Most important features (permutation importance, test PR-AUC drop)", ""]
    for imp in r["permutation_importance"][:8]:
        lines.append(f"- `{imp['feature']}`: {imp['mean']:.4f} ± {imp['std']:.4f}")
    return "\n".join(lines) + "\n"
