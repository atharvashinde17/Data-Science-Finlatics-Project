import json

import numpy as np
import pandas as pd
import pytest

from bankmarketing import config, data, evaluate
from bankmarketing.features import FeatureEngineer, build_preprocessor
from bankmarketing.models import Settings, candidates


@pytest.fixture(scope="module")
def df():
    return data.load()


def test_dataset_loads_and_validates(df):
    assert len(df) == 45211
    assert set(df[config.TARGET].unique()) == {0, 1}
    assert 0.11 < df[config.TARGET].mean() < 0.12


def test_comma_separated_copies_are_accepted(tmp_path, df):
    raw = data.load_raw()
    path = tmp_path / "Banking_data.csv"
    raw.head(50).to_csv(path, index=False)
    assert len(data.load(path)) == 50


def test_validation_rejects_bad_data():
    raw = data.load_raw().head(100)
    with pytest.raises(data.DataValidationError, match="Missing columns"):
        data.validate(raw.drop(columns=["age"]))
    bad = raw.copy()
    bad.loc[0, "month"] = "smarch"
    with pytest.raises(data.DataValidationError, match="month"):
        data.validate(bad)
    neg = raw.copy()
    neg.loc[0, "campaign"] = 0
    with pytest.raises(data.DataValidationError):
        data.validate(neg)


def test_feature_engineering(df):
    X, _ = data.split_features_target(df.head(500))
    out = FeatureEngineer().transform(X)
    assert {"was_contacted_before", "days_since_contact", "log_campaign", "quarter"} <= set(out.columns)
    assert (out.loc[X["pdays"] == -1, "days_since_contact"] == 0).all()
    assert (out.loc[X["pdays"] == -1, "was_contacted_before"] == 0).all()
    assert out["quarter"].isin({"q1", "q2", "q3", "q4"}).all()


def test_pre_call_features_exclude_duration_and_target(df):
    X, _ = data.split_features_target(df)
    assert "duration" not in X.columns and config.TARGET not in X.columns
    Xd, _ = data.split_features_target(df, include_leaky=True)
    assert "duration" in Xd.columns


def test_preprocessor_output_is_finite(df):
    X, _ = data.split_features_target(df.head(2000))
    Z = build_preprocessor().fit_transform(X)
    assert Z.shape[0] == 2000 and np.isfinite(Z).all()


def test_unseen_categories_do_not_break_prediction(df):
    sample = df.sample(3000, random_state=0)
    X, y = data.split_features_target(sample)
    pipe = candidates(False, Settings.quick())["Logistic Regression"].fit(X, y)
    new = X.head(5).copy()
    new["job"] = "astronaut"
    assert pipe.predict_proba(new).shape == (5, 2)


def test_models_learn_signal(df):
    sample = df.sample(6000, random_state=1)
    X, y = data.split_features_target(sample)
    n = 4500
    for name, pipe in candidates(False, Settings.quick()).items():
        p = pipe.fit(X.iloc[:n], y.iloc[:n]).predict_proba(X.iloc[n:])[:, 1]
        assert evaluate.roc_auc_score(y.iloc[n:], p) > 0.68, name


def test_gains_and_profit_math():
    y = np.array([1, 0, 1, 0, 0, 0, 0, 0, 0, 1])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    g = evaluate.gains(y, p, shares=(0.2, 0.3))
    assert g["top_20pct"]["share_of_subscribers"] == pytest.approx(1 / 3)
    assert g["top_30pct"]["share_of_subscribers"] == pytest.approx(2 / 3)
    r = evaluate.campaign_profit(y, p, 0.65, call_cost=5, value=50)
    assert r == {"calls": 3, "share_called": 0.3, "subscribers_reached": 2, "share_of_subscribers_reached": 2 / 3,
                 "profit": 2 * 50 - 3 * 5}
    # with expensive calls (20 per call), calling the top 3 beats calling everyone
    assert evaluate.best_profit_threshold(y, p, call_cost=20, value=50) == pytest.approx(0.7)


def test_quick_pipeline_end_to_end(tmp_path):
    from bankmarketing.pipeline import run
    real_summary = config.REPORTS_DIR / "eda_summary.json"
    before = real_summary.read_bytes() if real_summary.exists() else None
    r = run(quick=True, figures_dir=tmp_path / "fig", reports_dir=tmp_path / "rep", models_dir=tmp_path / "mod",
            log=lambda *_: None)
    assert r["best_model_test"]["roc_auc"] > 0.7
    assert len(list((tmp_path / "fig").glob("*.png"))) == 11
    assert json.loads((tmp_path / "rep" / "metrics.json").read_text())["data"]["quick_mode"] is True
    assert (tmp_path / "rep" / "eda_summary.json").exists()
    # the test run must never overwrite the real reports
    assert (real_summary.read_bytes() if real_summary.exists() else None) == before

    from bankmarketing.predict import score
    import joblib
    bundle = joblib.load(tmp_path / "mod" / "model.joblib")
    clients = data.load_raw().head(20).drop(columns=["y", "duration"])
    ranked = score(clients, bundle)
    assert list(ranked["priority_rank"]) == list(range(1, 21))
    assert ranked["subscribe_probability"].is_monotonic_decreasing
