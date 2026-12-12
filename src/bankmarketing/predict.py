"""Score a list of clients with the trained model and rank them for the next campaign.

    python -m bankmarketing.predict clients.csv --out ranked_clients.csv

The input needs the client and campaign columns of the training data (not `y`, not `duration`).
Output: the input plus `subscribe_probability`, `priority_rank` and `call` (above the profit-optimal threshold).
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from . import config
from .data import load_raw


def score(clients: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    missing = set(bundle["features"]) - set(clients.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    X = clients[bundle["features"]].copy()
    for col in config.CATEGORICAL:
        X[col] = X[col].astype(str).str.strip().str.lower()
    out = clients.copy()
    out["subscribe_probability"] = bundle["model"].predict_proba(X)[:, 1].round(4)
    out["priority_rank"] = out["subscribe_probability"].rank(ascending=False, method="first").astype(int)
    out["call"] = out["subscribe_probability"] >= bundle["threshold"]
    return out.sort_values("priority_rank")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("csv", type=Path)
    parser.add_argument("--model", type=Path, default=config.MODELS_DIR / "model.joblib")
    parser.add_argument("--out", type=Path, default=Path("ranked_clients.csv"))
    args = parser.parse_args()
    ranked = score(load_raw(args.csv), joblib.load(args.model))
    ranked.to_csv(args.out, index=False)
    print(f"{len(ranked):,} clients scored; {int(ranked['call'].sum()):,} recommended for a call -> {args.out}")


if __name__ == "__main__":
    main()
