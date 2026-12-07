"""Project settings: paths, sample design, scorecard scaling and ECL assumptions.

Every path can be overridden with an environment variable (used by the smoke test).
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _path(env: str, default: Path) -> Path:
    return Path(os.environ.get(env, default))


RAW_DIR = _path("CR_RAW_DIR", ROOT / "data" / "raw")
PROCESSED_DIR = _path("CR_PROCESSED_DIR", ROOT / "data" / "processed")
FIG_DIR = _path("CR_FIG_DIR", ROOT / "reports" / "figures")
SQL_DIR = ROOT / "sql"

RAW_FILE = "accepted_2007_to_2018Q4.csv"
DB_PATH = PROCESSED_DIR / "lendingclub.duckdb"
BINNING_PATH = PROCESSED_DIR / "binning_process.pkl"
SELECTION_PATH = PROCESSED_DIR / "selected_characteristics.json"
SCORECARD_PATH = PROCESSED_DIR / "scorecard.json"
SCORES_PATH = PROCESSED_DIR / "scores.parquet"
GBM_PATH = PROCESSED_DIR / "gbm_scores.parquet"

# --- Sample design -------------------------------------------------------------------
TERM_MONTHS = 36
DEV_YEARS = (2013, 2014)             # development sample (random train / test split); 2012 is
                                     # left out: six bureau fields were not collected before Sep 2012
OOT_YEARS = (2015,)                  # out-of-time validation
TEST_SHARE = 0.30
SEED = 42
GOOD_STATUS = ("Fully Paid",)
BAD_STATUS = ("Charged Off", "Default")
PORTFOLIO_STATUS = ("Current", "In Grace Period", "Late (16-30 days)", "Late (31-120 days)", "Default")

# --- Scorecard -------------------------------------------------------------------------
MIN_IV = 0.02          # drop characteristics with weaker information value
MAX_CORR = 0.70        # drop the weaker of two characteristics correlated above this
MAX_PVALUE = 0.05
PDO = 20               # points to double the odds
BASE_SCORE = 600       # score at the base odds
BASE_ODDS = 50         # good:bad odds at the base score

# Risk grades by maximum lifetime PD (A <= 5%, B <= 10%, C <= 17%, D <= 25%, E above)
GRADE_LABELS = ("A", "B", "C", "D", "E")
GRADE_PD_UPPER = (0.05, 0.10, 0.17, 0.25)

# Cut-off economics (illustrative): annual funding + servicing cost on the average balance
COST_RATE_ANNUAL = 0.05
CALIBRATION_PATH = PROCESSED_DIR / "calibration.json"
TIMING_CURVE_PATH = PROCESSED_DIR / "timing_curve.json"

# --- Monitoring thresholds -------------------------------------------------------------
PSI_WARN = 0.10
PSI_ALERT = 0.25

# --- ECL (PSAK 71) assumptions (illustrative) -----------------------------------------
# Stage 1 = Current; Stage 2 = missed a payment but not yet 30 days late;
# Stage 3 = more than 30 days late or in default (Lending Club's 31-120 bucket cannot be
# split at 90 days, so it is treated as credit-impaired: a conservative choice).
STAGE_MAP = {
    "Current": 1,
    "In Grace Period": 2,
    "Late (16-30 days)": 2,
    "Late (31-120 days)": 3,
    "Default": 3,
}
# Minimum lifetime PD for Stage 2 loans by status (roll-rate style assumption)
STAGE2_PD_FLOOR = {"In Grace Period": 0.20, "Late (16-30 days)": 0.50}
# Forward-looking macro scenarios: PD multiplier and probability weight
SCENARIOS = {"upside": (0.85, 0.20), "base": (1.00, 0.50), "downside": (1.35, 0.30)}


def ensure_dirs() -> None:
    for d in (PROCESSED_DIR, FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
