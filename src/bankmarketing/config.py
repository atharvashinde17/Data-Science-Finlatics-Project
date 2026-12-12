"""Paths, column groups and settings shared by the whole project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "bank-full.csv"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = ROOT / "models"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

TARGET = "y"
NUMERIC = ["age", "balance", "day", "duration", "campaign", "pdays", "previous"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan", "contact", "month", "poutcome"]
ALL_FEATURES = NUMERIC + CATEGORICAL

# "duration" (length of the last call) is only known after the call has ended, and a call of 0 s always
# means "no". It explains the outcome but cannot be used to decide whom to call, so the deployable
# ("pre-call") model leaves it out; the "benchmark" model keeps it to show how much it inflates scores.
LEAKY = ["duration"]

MONTH_ORDER = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

ALLOWED_VALUES = {
    "job": {"admin.", "blue-collar", "entrepreneur", "housemaid", "management", "retired", "self-employed",
            "services", "student", "technician", "unemployed", "unknown"},
    "marital": {"married", "single", "divorced"},
    "education": {"primary", "secondary", "tertiary", "unknown"},
    "default": {"yes", "no"},
    "housing": {"yes", "no"},
    "loan": {"yes", "no"},
    "contact": {"cellular", "telephone", "unknown"},
    "month": set(MONTH_ORDER),
    "poutcome": {"success", "failure", "other", "unknown"},
    "y": {"yes", "no"},
}

# Illustrative campaign economics for choosing a decision threshold (change to the bank's real figures):
# each call costs CALL_COST; each subscription is worth SUBSCRIPTION_VALUE in expected margin.
CALL_COST = 5.0
SUBSCRIPTION_VALUE = 50.0
