"""Metrics, business metrics (gains, lift, profit-optimal threshold) and evaluation figures."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.calibration import calibration_curve  # noqa: E402
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix, f1_score,  # noqa: E402
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)

from . import config  # noqa: E402

ACCENT = "#2a9d8f"


def classification_metrics(y_true, proba, threshold: float) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "threshold": threshold,
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def campaign_profit(y_true, proba, threshold: float, call_cost=config.CALL_COST,
                    value=config.SUBSCRIPTION_VALUE) -> dict:
    """Calling everyone above the threshold: calls made, subscribers reached and net profit."""
    y_true = np.asarray(y_true)
    called = proba >= threshold
    hits = int(y_true[called].sum())
    calls = int(called.sum())
    return {"calls": calls, "share_called": calls / len(y_true), "subscribers_reached": hits,
            "share_of_subscribers_reached": hits / max(1, int(y_true.sum())),
            "profit": hits * value - calls * call_cost}


def best_profit_threshold(y_true, proba, call_cost=config.CALL_COST, value=config.SUBSCRIPTION_VALUE) -> float:
    """Threshold that maximises campaign profit (chosen on out-of-fold training predictions, not the test set)."""
    grid = np.unique(np.round(proba, 3))
    profits = [campaign_profit(y_true, proba, t, call_cost, value)["profit"] for t in grid]
    return float(grid[int(np.argmax(profits))])


def gains(y_true, proba, shares=(0.1, 0.2, 0.3, 0.5)) -> dict:
    """Cumulative gains: calling the top x% of clients ranked by the model reaches what % of all subscribers?"""
    y_true = np.asarray(y_true)
    order = np.argsort(-proba)
    total = y_true.sum()
    out = {}
    for s in shares:
        k = int(round(s * len(y_true)))
        captured = y_true[order[:k]].sum() / total
        out[f"top_{int(s * 100)}pct"] = {"share_of_subscribers": float(captured), "lift": float(captured / s)}
    return out


# --- figures --------------------------------------------------------------------------------------------

def _save(fig, outdir: Path, name: str) -> str:
    outdir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(outdir / name, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return name


def plot_roc_pr(y_true, probas: dict, outdir: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    base = np.mean(y_true)
    for name, p in probas.items():
        fpr, tpr, _ = roc_curve(y_true, p)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC {roc_auc_score(y_true, p):.3f})")
        prec, rec, _ = precision_recall_curve(y_true, p)
        axes[1].plot(rec, prec, label=f"{name} (AP {average_precision_score(y_true, p):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="random")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curves (test set)")
    axes[1].axhline(base, color="k", ls="--", lw=1, label=f"random ({base:.3f})")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (test set)")
    for ax in axes:
        ax.legend(fontsize=8)
    return _save(fig, outdir, "07_roc_pr_curves.png")


def plot_gains(y_true, proba, outdir: Path, label: str) -> str:
    y_true = np.asarray(y_true)
    order = np.argsort(-proba)
    captured = np.concatenate([[0], np.cumsum(y_true[order]) / y_true.sum()])
    x = np.linspace(0, 1, len(captured))
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.plot(x * 100, captured * 100, color=ACCENT, lw=2, label=label)
    ax.plot([0, 100], [0, 100], "k--", lw=1, label="random calling")
    for s in (0.2, 0.3):
        k = int(round(s * len(y_true)))
        ax.scatter([s * 100], [captured[k] * 100], color="#e76f51", zorder=3)
        ax.annotate(f"call top {int(s * 100)}% -> reach {captured[k]:.0%}", (s * 100, captured[k] * 100),
                    textcoords="offset points", xytext=(8, -14), fontsize=9)
    ax.set(xlabel="% of clients called (highest score first)", ylabel="% of all subscribers reached",
           title="Cumulative gains (test set)")
    ax.legend(loc="lower right")
    return _save(fig, outdir, "08_gains_chart.png")


def plot_calibration_confusion(y_true, proba, threshold: float, outdir: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    frac, mean = calibration_curve(y_true, proba, n_bins=10, strategy="quantile")
    axes[0].plot(mean, frac, "o-", color=ACCENT, label="model")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, label="perfectly calibrated")
    axes[0].set(xlabel="Predicted probability", ylabel="Observed subscription rate",
                title="Calibration (class weights inflate probabilities)")
    axes[0].legend()
    cm = confusion_matrix(y_true, (proba >= threshold).astype(int))
    axes[1].imshow(cm, cmap="Greens")
    for (i, j), v in np.ndenumerate(cm):
        axes[1].text(j, i, f"{v:,}", ha="center", va="center", fontsize=12)
    axes[1].set(xticks=[0, 1], yticks=[0, 1], xticklabels=["no call", "call"], yticklabels=["not subscribed", "subscribed"],
                title=f"Confusion matrix at profit-optimal threshold {threshold:.2f}")
    axes[1].grid(False)
    return _save(fig, outdir, "09_calibration_confusion.png")


def plot_leakage(pre_call: dict, benchmark: dict, outdir: Path) -> str:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    labels = ["ROC-AUC", "PR-AUC"]
    x = np.arange(2)
    a = [pre_call["roc_auc"], pre_call["pr_auc"]]
    b = [benchmark["roc_auc"], benchmark["pr_auc"]]
    ax.bar(x - 0.18, a, 0.36, color=ACCENT, label="pre-call model (deployable)")
    ax.bar(x + 0.18, b, 0.36, color="#e9c46a", label="with call duration (leaks the outcome)")
    for xi, v in zip(list(x - 0.18) + list(x + 0.18), a + b):
        ax.text(xi, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 1.05), title="Effect of the leaky 'duration' feature (test set)")
    ax.legend(loc="lower right", fontsize=8)
    return _save(fig, outdir, "10_duration_leakage.png")


def plot_importance(importance, outdir: Path) -> str:
    imp = importance.sort_values("mean").tail(15)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(imp["feature"], imp["mean"], xerr=imp["std"], color=ACCENT)
    ax.set(xlabel="Drop in PR-AUC when the feature is shuffled", title="Permutation importance (pre-call model, test set)")
    return _save(fig, outdir, "11_permutation_importance.png")
