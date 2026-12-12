"""Feature engineering and preprocessing, as scikit-learn transformers (fitted on training data only)."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Adds domain features. Stateless, so it cannot leak information from the test set.

    - was_contacted_before: pdays == -1 means "never contacted in a previous campaign";
    - days_since_contact: pdays with the -1 sentinel replaced by 0 (the flag above carries the meaning);
    - log_* : log1p of right-skewed counts and a signed log of balance (which can be negative);
    - quarter: calendar quarter of the last contact, a coarser seasonality signal than month.
    """

    def fit(self, X, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["was_contacted_before"] = (X["pdays"] != -1).astype(int)
        X["days_since_contact"] = X["pdays"].where(X["pdays"] != -1, 0)
        X["log_campaign"] = np.log1p(X["campaign"])
        X["log_previous"] = np.log1p(X["previous"])
        X["log_balance"] = np.sign(X["balance"]) * np.log1p(np.abs(X["balance"]))
        X["quarter"] = X["month"].map({m: f"q{i // 3 + 1}" for i, m in enumerate(config.MONTH_ORDER)})
        return X.drop(columns=["pdays", "campaign", "previous", "balance"])

    def get_feature_names_out(self, input_features=None):
        return None


ENGINEERED_NUMERIC = ["was_contacted_before", "days_since_contact", "log_campaign", "log_previous", "log_balance"]


def build_preprocessor(include_leaky: bool = False, scale: bool = True) -> Pipeline:
    """Feature engineering + imputation + one-hot encoding (+ scaling for linear models)."""
    numeric = ["age", "day"] + ENGINEERED_NUMERIC + (["duration"] if include_leaky else [])
    categorical = config.CATEGORICAL + ["quarter"]
    num_steps = [("impute", SimpleImputer(strategy="median"))] + ([("scale", StandardScaler())] if scale else [])
    columns = ColumnTransformer([
        ("num", Pipeline(num_steps), numeric),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categorical),
    ], verbose_feature_names_out=False)
    return Pipeline([("engineer", FeatureEngineer()), ("columns", columns)])
