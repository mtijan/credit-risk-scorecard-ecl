"""Risk grades and approval cut-off strategy."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def score_bands(score: pd.Series, y: pd.Series, n: int = 10) -> pd.DataFrame:
    """Gains table by score decile (lowest scores = riskiest first)."""
    df = pd.DataFrame({"score": score, "bad": y})
    df["band"] = pd.qcut(df["score"], n, duplicates="drop")
    t = df.groupby("band", observed=True).agg(n=("bad", "size"), bads=("bad", "sum"),
                                              min_score=("score", "min"), max_score=("score", "max"))
    t["bad_rate"] = t["bads"] / t["n"]
    t["cum_bads_share"] = t["bads"].cumsum() / t["bads"].sum()
    t["cum_pop_share"] = t["n"].cumsum() / t["n"].sum()
    return t


def grade_from_pd(pd_: pd.Series, upper=config.GRADE_PD_UPPER, labels=config.GRADE_LABELS) -> pd.Series:
    """Risk grade from the (calibrated) lifetime PD: A <= upper[0], B <= upper[1], ..."""
    bins = [0.0] + list(upper) + [1.0]
    return pd.cut(pd_, bins, labels=list(labels), include_lowest=True).astype(str)


def cutoff_curve(df: pd.DataFrame, score_col: str = "score", step: int = 5) -> pd.DataFrame:
    """For every candidate cut-off: approval rate, bad rate of approved, realised profit."""
    s = df[score_col]
    rows = []
    for c in np.arange(np.floor(s.min() / step) * step, np.ceil(s.max() / step) * step + step, step):
        appr = df[s >= c]
        if len(appr) == 0:
            continue
        rows.append({
            "cutoff": c,
            "approval_rate": len(appr) / len(df),
            "bad_rate": appr["bad"].mean(),
            "profit": appr["net_profit"].sum(),
            "profit_per_applicant": appr["net_profit"].sum() / len(df),
            "approved": len(appr),
        })
    return pd.DataFrame(rows).set_index("cutoff")


def add_profit_after_costs(df: pd.DataFrame, cost_rate: float) -> pd.Series:
    """Realised net cash minus an annual funding + servicing cost on the average balance.

    Average balance of an amortising loan ~ half the funded amount, carried for the months
    between issue and the last payment.
    """
    months = ((df["last_pymnt_date"].dt.year - df["issue_date"].dt.year) * 12
              + (df["last_pymnt_date"].dt.month - df["issue_date"].dt.month)).fillna(0).clip(lower=0)
    cost = cost_rate * df["funded_amnt"] * 0.5 * months / 12
    return df["net_profit"] - cost
