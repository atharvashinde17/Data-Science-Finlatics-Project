"""Model explanation: permutation importance on the original input columns."""
import pandas as pd
from sklearn.inspection import permutation_importance

from . import config


def permutation_importances(pipe, X_test: pd.DataFrame, y_test: pd.Series, repeats: int = 5) -> pd.DataFrame:
    """How much the test PR-AUC drops when each original column is shuffled (whole pipeline, so the
    engineered and one-hot columns of a feature are shuffled together)."""
    r = permutation_importance(pipe, X_test, y_test, scoring="average_precision", n_repeats=repeats,
                               random_state=config.RANDOM_STATE, n_jobs=-1)
    return (pd.DataFrame({"feature": X_test.columns, "mean": r.importances_mean, "std": r.importances_std})
            .sort_values("mean", ascending=False).reset_index(drop=True))
