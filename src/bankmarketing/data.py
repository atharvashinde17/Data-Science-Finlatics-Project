"""Loading, validating and cleaning the bank marketing data."""
from pathlib import Path

import pandas as pd

from . import config


class DataValidationError(ValueError):
    """The data does not have the expected columns, types or values."""


def load_raw(path: str | Path = config.DATA_PATH) -> pd.DataFrame:
    """Reads the CSV. Accepts the UCI file (';'-separated) and comma-separated copies such as Banking_data.csv."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python scripts/download_data.py` first.")
    with path.open(encoding="utf-8") as f:
        header = f.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    return pd.read_csv(path, sep=sep)


def validate(df: pd.DataFrame) -> pd.DataFrame:
    """Checks columns, numeric types, value domains and basic sanity rules. Returns df unchanged."""
    missing = set(config.ALL_FEATURES + [config.TARGET]) - set(df.columns)
    if missing:
        raise DataValidationError(f"Missing columns: {sorted(missing)}")
    for col in config.NUMERIC:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise DataValidationError(f"Column {col!r} should be numeric")
    for col, allowed in config.ALLOWED_VALUES.items():
        unexpected = set(df[col].dropna().astype(str).str.strip().str.lower()) - allowed
        if unexpected:
            raise DataValidationError(f"Unexpected values in {col!r}: {sorted(unexpected)[:5]}")
    if (df["age"] < 17).any() or (df["age"] > 100).any():
        raise DataValidationError("Ages outside 17-100")
    if (df["duration"] < 0).any() or (df["campaign"] < 1).any() or (df["previous"] < 0).any():
        raise DataValidationError("Negative durations or contact counts")
    if not df["day"].between(1, 31).all():
        raise DataValidationError("Day of month outside 1-31")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Normalises text columns, drops exact duplicate rows and encodes the target as 0/1.

    "unknown" is kept as its own category: in this data it is informative (for example contact="unknown"
    marks a period when the channel was not recorded) rather than missing at random.
    """
    df = df.copy()
    for col in config.CATEGORICAL + [config.TARGET]:
        df[col] = df[col].astype(str).str.strip().str.lower()
    df = df.drop_duplicates().reset_index(drop=True)
    df[config.TARGET] = (df[config.TARGET] == "yes").astype(int)
    return df


def load(path: str | Path = config.DATA_PATH) -> pd.DataFrame:
    """Load, validate and clean in one step. Rows stay in their original (chronological) order."""
    return clean(validate(load_raw(path)))


def split_features_target(df: pd.DataFrame, include_leaky: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    features = [c for c in config.ALL_FEATURES if include_leaky or c not in config.LEAKY]
    return df[features], df[config.TARGET]
