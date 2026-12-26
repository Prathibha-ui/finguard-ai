"""Central configuration for Phase 1.

Keeping paths, split ratios, and business cost assumptions in one place
makes experiments easy to reproduce and explain in an interview.
"""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
TRAIN_TRANSACTION_FILE = RAW_DATA_DIR / "train_transaction.csv"
TRAIN_IDENTITY_FILE = RAW_DATA_DIR / "train_identity.csv"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

# Reproducibility
RANDOM_SEED = 42

# Column names
ID_COL = "TransactionID"
TIME_COL = "TransactionDT"
AMT_COL = "TransactionAmt"
TARGET_COL = "isFraud"

# Chronological split ratios (train -> val -> test)
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Cleaning cutoff computed on the training split only
MAX_MISSING_RATIO = 0.90

# Max unique values in train for one-hot encoding in Logistic Regression
LOW_CARD_MAX_UNIQUE = 30

# Explicit business costs used to pick the validation threshold (USD)
# FN = missed fraud; FP = false alarm (review cost + customer friction)
COST_FN = 200.0
COST_FP = 10.0

# Lookback windows (in seconds) for past-only velocity features
VELOCITY_WINDOWS = {
    "1h": 3600,
    "24h": 86400,
}
