"""Expected credit loss (PSAK 71 / IFRS 9) for an amortising loan portfolio.

For every loan and every remaining month t:

    ECL = sum_t  marginal PD_t  x  LGD  x  EAD_t  x  discount factor_t

* Lifetime PD of a new loan comes from the scorecard (probability of default over the
  36-month term). It is spread over the months with the empirical **default timing
  curve** (share of all defaults that happen in month m of the loan's life), and made
  conditional on the loan having survived to its current age.
* EAD_t is the outstanding principal at the start of month t from the loan's own
  amortisation schedule (rate and instalment).
* Cash flows are discounted at the loan's own interest rate (effective interest rate).
* Stage 1 uses the next 12 months, Stage 2 the whole remaining life, Stage 3 is already
  in default (PD = 1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


def timing_curve(default_month: pd.Series, term: int = config.TERM_MONTHS) -> np.ndarray:
    """Cumulative share of defaults by month of life. Returns F with F[0] = 0, F[term] = 1."""
    m = default_month.clip(1, term).astype(int)
    counts = np.bincount(m, minlength=term + 1)[: term + 1].astype(float)
    counts[0] = 0.0
    return np.cumsum(counts) / counts.sum()


def marginal_pd_matrix(pd_life: np.ndarray, age: np.ndarray, F: np.ndarray, horizon: int) -> np.ndarray:
    """Conditional probability of defaulting in each of the next `horizon` months.

    pd_life: lifetime PD of each loan at origination; age: months already on book.
    Months beyond the end of the term get 0.
    """
    term = len(F) - 1
    n = len(pd_life)
    out = np.zeros((n, horizon))
    surv = np.clip(1 - pd_life * F[np.clip(age, 0, term)], 1e-9, None)
    for t in range(1, horizon + 1):
        m = age + t
        valid = m <= term
        mm = np.clip(m, 1, term)
        out[:, t - 1] = np.where(valid, pd_life * (F[mm] - F[mm - 1]) / surv, 0.0)
    return out


def ead_and_discount(balance: np.ndarray, annual_rate: np.ndarray, instalment: np.ndarray,
                     horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Outstanding principal at the start of each future month, and the discount factor."""
    r = annual_rate / 12.0
    n = len(balance)
    ead = np.zeros((n, horizon))
    df = np.zeros((n, horizon))
    b = balance.astype(float).copy()
    for t in range(horizon):
        ead[:, t] = b
        df[:, t] = (1 + r) ** -(t + 1)
        b = np.maximum(b * (1 + r) - instalment, 0.0)
    return ead, df


def compute_ecl(portfolio: pd.DataFrame, F: np.ndarray, pd_multiplier: float = 1.0,
                lgd_multiplier: float = 1.0) -> pd.DataFrame:
    """ECL per loan for one macro scenario.

    portfolio needs: status, stage, balance, annual_rate, instalment, age, remaining,
    pd_life (calibrated PD over the full term, as at origination), lgd.
    Works month by month so memory stays proportional to the number of loans.
    """
    p = portfolio
    term = len(F) - 1
    pd_life = p["pd_life"].to_numpy(float)
    age = np.clip(p["age"].to_numpy(int), 0, term)
    remaining = p["remaining"].to_numpy(int)
    balance = p["balance"].to_numpy(float)
    r = p["annual_rate"].to_numpy(float) / 12.0
    instalment = p["instalment"].to_numpy(float)
    lgd = np.clip(p["lgd"].to_numpy(float) * lgd_multiplier, 0.0, 1.0)
    stage = p["stage"].to_numpy()

    # probability of surviving to today, and remaining-life PD before any floor
    surv = np.clip(1 - pd_life * F[age], 1e-9, None)
    end = np.clip(age + remaining, 0, term)
    cum = pd_life * (F[end] - F[age]) / surv * pd_multiplier
    # Stage 2 floors: a loan that already missed payments has at least this lifetime PD
    floor = p["status"].map(config.STAGE2_PD_FLOOR).fillna(0.0).to_numpy(float)
    scale = pd_multiplier * np.where((floor > cum) & (cum > 0), floor / np.where(cum > 0, cum, 1), 1.0)

    n = len(p)
    ecl_12m, ecl_life, pd_12m, pd_lt = (np.zeros(n) for _ in range(4))
    b = balance.copy()
    for t in range(1, int(max(remaining.max(), 12)) + 1):
        m = age + t
        valid = (t <= remaining) & (m <= term)
        mm = np.clip(m, 1, term)
        marg = np.where(valid, np.minimum(pd_life * (F[mm] - F[mm - 1]) / surv * scale, 1.0), 0.0)
        loss = marg * lgd * b * (1 + r) ** -t
        ecl_life += loss
        pd_lt += marg
        if t <= 12:
            ecl_12m += loss
            pd_12m += marg
        b = np.maximum(b * (1 + r) - instalment, 0.0)

    ecl = np.where(stage == 1, ecl_12m, ecl_life)
    ecl = np.where(stage == 3, lgd * balance, ecl)
    out = p[["stage"]].copy()
    out["pd_12m"] = np.where(stage == 3, 1.0, np.minimum(pd_12m, 1.0))
    out["pd_lifetime"] = np.where(stage == 3, 1.0, np.minimum(pd_lt, 1.0))
    out["ecl_12m"] = ecl_12m
    out["ecl_lifetime"] = ecl_life
    out["ecl"] = ecl
    return out


def scenario_weighted_ecl(portfolio: pd.DataFrame, F: np.ndarray,
                          scenarios: dict = config.SCENARIOS) -> tuple[pd.Series, pd.DataFrame]:
    """Probability-weighted ECL across macro scenarios. Returns (weighted ECL per loan, summary)."""
    rows, weighted = [], 0.0
    for name, (mult, weight) in scenarios.items():
        e = compute_ecl(portfolio, F, mult)["ecl"]
        weighted = weighted + weight * e
        rows.append({"scenario": name, "pd_multiplier": mult, "weight": weight, "ecl": e.sum()})
    return weighted, pd.DataFrame(rows).set_index("scenario")
