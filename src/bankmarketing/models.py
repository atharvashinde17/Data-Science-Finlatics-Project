"""Candidate models, cross-validation and hyperparameter tuning."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

from . import config
from .features import build_preprocessor


@dataclass
class Settings:
    """Compute budget. `quick` is used by the tests and CI on a sample of the data."""
    cv_folds: int = config.CV_FOLDS
    rf_trees: int = 400
    search_iter: int = 25
    search_folds: int = 3

    @classmethod
    def quick(cls) -> "Settings":
        return cls(cv_folds=3, rf_trees=60, search_iter=3, search_folds=2)


def candidates(include_leaky: bool, settings: Settings) -> dict[str, Pipeline]:
    """The three model families compared. Class imbalance (~12 % positives) is handled with class weights."""
    rs = config.RANDOM_STATE
    return {
        "Logistic Regression": Pipeline([
            ("prep", build_preprocessor(include_leaky, scale=True)),
            ("model", LogisticRegression(max_iter=2000, class_weight="balanced")),
        ]),
        "Random Forest": Pipeline([
            ("prep", build_preprocessor(include_leaky, scale=False)),
            ("model", RandomForestClassifier(n_estimators=settings.rf_trees, min_samples_leaf=5,
                                             class_weight="balanced_subsample", n_jobs=-1, random_state=rs)),
        ]),
        "Gradient Boosting": Pipeline([
            ("prep", build_preprocessor(include_leaky, scale=False)),
            ("model", HistGradientBoostingClassifier(class_weight="balanced", random_state=rs)),
        ]),
    }


GB_SEARCH_SPACE = {
    "model__learning_rate": [0.03, 0.05, 0.08, 0.12],
    "model__max_iter": [200, 300, 500],
    "model__max_leaf_nodes": [15, 31, 63],
    "model__min_samples_leaf": [20, 50, 100],
    "model__l2_regularization": [0.0, 0.1, 1.0],
}


def tune_gradient_boosting(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, settings: Settings) -> tuple[Pipeline, dict]:
    """Randomised search over the gradient-boosting hyperparameters, scored by average precision (PR-AUC)."""
    search = RandomizedSearchCV(
        pipe, GB_SEARCH_SPACE, n_iter=settings.search_iter, scoring="average_precision", n_jobs=-1,
        cv=StratifiedKFold(settings.search_folds, shuffle=True, random_state=config.RANDOM_STATE),
        random_state=config.RANDOM_STATE, refit=False)
    search.fit(X, y)
    params = search.best_params_
    return pipe.set_params(**params), {k.replace("model__", ""): v for k, v in params.items()}


def cross_validate_models(models: dict[str, Pipeline], X: pd.DataFrame, y: pd.Series, settings: Settings) -> pd.DataFrame:
    """Stratified k-fold scores on the training data: ROC-AUC and PR-AUC (mean and std)."""
    cv = StratifiedKFold(settings.cv_folds, shuffle=True, random_state=config.RANDOM_STATE)
    rows = []
    for name, pipe in models.items():
        s = cross_validate(pipe, X, y, cv=cv, scoring=["roc_auc", "average_precision"], n_jobs=1)
        rows.append({"model": name,
                     "cv_roc_auc": np.mean(s["test_roc_auc"]), "cv_roc_auc_std": np.std(s["test_roc_auc"]),
                     "cv_pr_auc": np.mean(s["test_average_precision"]), "cv_pr_auc_std": np.std(s["test_average_precision"]),
                     "fit_seconds": np.mean(s["fit_time"])})
    return pd.DataFrame(rows).sort_values("cv_pr_auc", ascending=False).reset_index(drop=True)
