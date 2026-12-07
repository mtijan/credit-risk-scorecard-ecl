"""Build the DuckDB database from the raw Lending Club file and load modelling tables."""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from . import config

NUMERIC_FEATURES = [
    "loan_amnt", "annual_inc", "dti", "fico", "delinq_2yrs", "inq_last_6mths",
    "mths_since_last_delinq", "mths_since_last_record", "open_acc", "pub_rec", "revol_bal",
    "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies", "acc_open_past_24mths",
    "bc_util", "percent_bc_gt_75", "tot_cur_bal", "total_rev_hi_lim", "num_actv_rev_tl",
    "mo_sin_old_rev_tl_op", "mths_since_recent_inq", "num_tl_op_past_12m", "avg_cur_bal",
    "bc_open_to_buy", "tot_hi_cred_lim", "pct_tl_nvr_dlq", "credit_history_months",
    "loan_to_income", "revol_bal_to_income", "emp_length_years",
]
CATEGORICAL_FEATURES = ["home_ownership_grp", "verification_status", "purpose"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Never used as model inputs: Lending Club's own risk pricing (benchmark only) and
# anything known only after the loan was issued.
BENCHMARK_COLUMNS = ["grade", "sub_grade", "int_rate"]
LEAKAGE_COLUMNS = ["out_prncp", "total_pymnt", "total_rec_prncp", "recoveries",
                   "collection_recovery_fee", "last_pymnt_date", "loan_status"]

DOWNLOAD_HELP = (
    "Raw file not found: {path}\n"
    "Download accepted_2007_to_2018Q4.csv from Kaggle (wordsforthewise/lending-club) or the\n"
    "Hugging Face mirror codesignal/lending-club-loan-accepted and put it in data/raw/."
)


def _sql_list(values) -> str:
    return ", ".join(f"'{v}'" if isinstance(v, str) else str(v) for v in values)


def connect(read_only: bool = True) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(config.DB_PATH), read_only=read_only)
    con.execute("SET enable_progress_bar = false").fetchall()
    return con


def run_sql_file(con, name: str, **params) -> None:
    sql = (config.SQL_DIR / name).read_text(encoding="utf-8")
    for key, value in params.items():
        sql = sql.replace("{" + key + "}", str(value))
    con.execute(sql).fetchall()


def build_database() -> duckdb.DuckDBPyConnection:
    raw = config.RAW_DIR / config.RAW_FILE
    if not raw.exists():
        raise FileNotFoundError(DOWNLOAD_HELP.format(path=raw))
    config.ensure_dirs()
    con = connect(read_only=False)
    run_sql_file(con, "01_staging.sql", raw_file=raw.as_posix())
    run_sql_file(
        con, "02_marts.sql",
        dev_years=_sql_list(config.DEV_YEARS), oot_years=_sql_list(config.OOT_YEARS),
        good_status=_sql_list(config.GOOD_STATUS), bad_status=_sql_list(config.BAD_STATUS),
        portfolio_status=_sql_list(config.PORTFOLIO_STATUS),
    )
    return con


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    for c in ("issue_date", "earliest_cr_date", "last_pymnt_date", "snapshot_date"):
        if c in df:
            df[c] = pd.to_datetime(df[c])
    # ratios with a zero or missing income are meaningless
    for c in ("loan_to_income", "revol_bal_to_income"):
        df[c] = df[c].replace([np.inf, -np.inf], np.nan)
    # negative DTI is a recording error
    df.loc[df["dti"] < 0, "dti"] = np.nan
    return df


def load_applications(con=None) -> pd.DataFrame:
    """Matured 36-month loans with outcome, plus a reproducible train/test/oot split."""
    own = con is None
    con = con or connect()
    df = con.sql("SELECT * FROM mart_application ORDER BY loan_id").df()
    if own:
        con.close()
    df = _clean(df)
    rng = np.random.default_rng(config.SEED)
    is_test = rng.random(len(df)) < config.TEST_SHARE
    df["split"] = np.where(df["sample"] == "oot", "oot", np.where(is_test, "test", "train"))
    return df


def load_portfolio(con=None) -> pd.DataFrame:
    own = con is None
    con = con or connect()
    df = con.sql("SELECT * FROM mart_portfolio ORDER BY loan_id").df()
    if own:
        con.close()
    return _clean(df)


def load_issued(columns: list[str] | None = None, con=None, years=range(2013, 2019)) -> pd.DataFrame:
    """Application characteristics of every 36-month individual loan issued in `years`
    (any status). Used to monitor how the applicant population shifts over time."""
    own = con is None
    con = con or connect()
    base = ["loan_id", "issue_date", "issue_year", "loan_status", "grade", "int_rate", "dti",
            "annual_inc", "loan_to_income", "revol_bal_to_income"]
    cols = ", ".join(dict.fromkeys(base + (columns or FEATURES)))
    df = con.sql(f"""
        SELECT {cols} FROM stg_features
        WHERE term = 36 AND application_type = 'Individual'
          AND issue_year IN ({_sql_list(years)})
    """).df()
    if own:
        con.close()
    return _clean(df)
