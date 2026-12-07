"""Classic application scorecard: WoE binning -> logistic regression -> points.

Steps
1. Optimal binning of every characteristic (optbinning), monotonic for numeric ones.
2. Keep characteristics with IV >= MIN_IV; of two highly correlated WoE variables keep
   the one with the higher IV.
3. Logistic regression on the WoE values (statsmodels, for p-values). Drop variables with
   a p-value above MAX_PVALUE or a coefficient with the wrong sign, one at a time.
4. Scale to points: score = offset + factor * ln(good:bad odds), with
   factor = PDO / ln 2 and offset = BASE_SCORE - factor * ln(BASE_ODDS).
"""
from __future__ import annotations

import json
import pickle
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from optbinning import BinningProcess
from scipy.optimize import brentq
from statsmodels.stats.outliers_influence import variance_inflation_factor

from . import config


# ------------------------------------------------------------------ binning
def fit_binning(X: pd.DataFrame, y: pd.Series, categorical: list[str]) -> BinningProcess:
    numeric = [c for c in X.columns if c not in categorical]
    fit_params = {c: {"monotonic_trend": "auto_asc_desc"} for c in numeric}
    bp = BinningProcess(
        variable_names=list(X.columns),
        categorical_variables=categorical,
        max_n_prebins=20,
        min_prebin_size=0.02,
        min_bin_size=0.03,
        binning_fit_params=fit_params,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bp.fit(X, y.to_numpy())
    return bp


def iv_table(bp: BinningProcess) -> pd.DataFrame:
    s = bp.summary()[["name", "dtype", "n_bins", "iv", "gini"]].set_index("name")
    s["iv"] = s["iv"].astype(float)
    s["strength"] = pd.cut(s["iv"], [-np.inf, 0.02, 0.1, 0.3, 0.5, np.inf],
                           labels=["useless", "weak", "medium", "strong", "suspicious"])
    return s.sort_values("iv", ascending=False)


def binning_table(bp: BinningProcess, name: str) -> pd.DataFrame:
    t = bp.get_binned_variable(name).binning_table.build()
    return t[~t.index.isin(["Totals"])]


def _transform(bp: BinningProcess, X: pd.DataFrame, cols, metric: str) -> pd.DataFrame:
    cols = list(cols or bp.variable_names)
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c in cols:
            x = X[c].to_numpy(dtype=object) if X[c].dtype.kind not in "fiub" else X[c].to_numpy(dtype=float)
            out[c] = bp.get_binned_variable(c).transform(x, metric=metric)
    return pd.DataFrame(out, index=X.index)


def woe(bp: BinningProcess, X: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """WoE value of every applicant on each characteristic (only `cols` are needed in X)."""
    return _transform(bp, X, cols, "woe").astype(float)


def bins(bp: BinningProcess, X: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Bin label of every applicant on each characteristic."""
    return _transform(bp, X, cols, "bins").astype(str)


def woe_sign(bp: BinningProcess, name: str) -> int:
    """+1 if higher WoE means more bads in optbinning's convention, -1 otherwise."""
    t = binning_table(bp, name)
    t = t[t["Count"] > 0]
    return int(np.sign(np.corrcoef(t["WoE"].astype(float), t["Event rate"].astype(float))[0, 1]))


# ------------------------------------------------------------------ selection
def drop_correlated(W: pd.DataFrame, iv: pd.Series, max_corr: float = config.MAX_CORR):
    keep = list(iv.sort_values(ascending=False).index)
    corr = W[keep].corr().abs()
    dropped = []
    for i, a in enumerate(list(keep)):
        if a in dropped:
            continue
        for b in keep[i + 1:]:
            if b not in dropped and corr.loc[a, b] > max_corr:
                dropped.append(b)
    return [c for c in keep if c not in dropped], dropped


def fit_logit(W: pd.DataFrame, y: pd.Series):
    model = sm.Logit(y.to_numpy(), sm.add_constant(W, has_constant="add"))
    return model.fit(disp=False, maxiter=200)


def stepwise_logit(W: pd.DataFrame, y: pd.Series, expected_sign: int,
                   max_p: float = config.MAX_PVALUE):
    """Backward elimination: drop the worst offender (wrong sign first, then highest
    p-value above max_p) until every coefficient is significant with the right sign."""
    cols = list(W.columns)
    log = []
    while True:
        res = fit_logit(W[cols], y)
        coef = res.params.drop("const")
        pvals = res.pvalues.drop("const")
        wrong = coef[np.sign(coef) != expected_sign]
        if len(wrong):
            worst = wrong.abs().idxmin()
            log.append((worst, "wrong sign", float(coef[worst])))
        elif (pvals > max_p).any():
            worst = pvals.idxmax()
            log.append((worst, "not significant", float(pvals[worst])))
        else:
            return res, cols, pd.DataFrame(log, columns=["dropped", "reason", "value"])
        cols.remove(worst)


def vif(W: pd.DataFrame) -> pd.Series:
    Xc = sm.add_constant(W, has_constant="add").to_numpy()
    return pd.Series([variance_inflation_factor(Xc, i + 1) for i in range(W.shape[1])],
                     index=W.columns, name="VIF")


# ------------------------------------------------------------------ scaling
def scaling(pdo=config.PDO, base_score=config.BASE_SCORE, base_odds=config.BASE_ODDS):
    factor = pdo / np.log(2)
    offset = base_score - factor * np.log(base_odds)
    return factor, offset


def points_table(bp: BinningProcess, params: pd.Series, cols: list[str]) -> pd.DataFrame:
    """Points for every bin of every characteristic in the model.

    params: logistic regression coefficients ("const" + one per characteristic).
    """
    factor, offset = scaling()
    alpha = params["const"]
    k = len(cols)
    rows = []
    for c in cols:
        beta = params[c]
        t = binning_table(bp, c)
        for _, r in t.iterrows():
            w = float(r["WoE"]) if r["Count"] > 0 else 0.0
            pts = -(beta * w + alpha / k) * factor + offset / k
            rows.append({"characteristic": c, "bin": str(r["Bin"]), "count": int(r["Count"]),
                         "bad_rate": float(r["Event rate"]) if r["Count"] > 0 else np.nan,
                         "woe": w, "points": pts})
    return pd.DataFrame(rows)


def score_from_logit(logit: np.ndarray) -> np.ndarray:
    """Score from log-odds of default: higher score = lower risk."""
    factor, offset = scaling()
    return offset - factor * logit


def pd_from_score(score: np.ndarray) -> np.ndarray:
    factor, offset = scaling()
    logit = (offset - np.asarray(score)) / factor
    return 1 / (1 + np.exp(-logit))


def predict(bp: BinningProcess, params: pd.Series, cols: list[str], X: pd.DataFrame,
            shift: float = 0.0) -> pd.DataFrame:
    """PD and score. `shift` is an intercept adjustment from recalibration (notebook 05)."""
    W = woe(bp, X, cols)
    logit = params["const"] + shift + W.to_numpy() @ params[cols].to_numpy()
    return pd.DataFrame({"pd": 1 / (1 + np.exp(-logit)), "score": score_from_logit(logit)}, index=X.index)


def applicant_points(bp: BinningProcess, params: pd.Series, cols: list[str], X: pd.DataFrame) -> pd.DataFrame:
    """Points each applicant receives on each characteristic (they add up to the score)."""
    factor, offset = scaling()
    k = len(cols)
    W = woe(bp, X, cols)
    return -(W * params[cols] + params["const"] / k) * factor + offset / k


def reason_codes(points: pd.DataFrame, pts_table: pd.DataFrame, n: int = 3) -> pd.Series:
    """Adverse-action reasons: characteristics where the applicant lost the most points
    compared with the best possible bin."""
    best = pts_table.groupby("characteristic")["points"].max()
    shortfall = best[points.columns] - points
    top = np.argsort(-shortfall.to_numpy(), axis=1)[:, :n]
    cols = np.array(points.columns)
    return pd.Series([", ".join(cols[r]) for r in top], index=points.index)


def intercept_shift(logit: np.ndarray, target_rate: float) -> float:
    """Constant to add to the log-odds so the average PD equals `target_rate`
    (calibration to the central tendency, keeping the ranking unchanged)."""
    logit = np.asarray(logit, dtype=float)
    return float(brentq(lambda a: np.mean(1 / (1 + np.exp(-(logit + a)))) - target_rate, -10, 10))


def save_model(bp: BinningProcess, params: pd.Series, cols: list[str]) -> None:
    with open(config.BINNING_PATH, "wb") as f:
        pickle.dump(bp, f)
    config.SCORECARD_PATH.write_text(json.dumps(
        {"intercept": float(params["const"]),
         "coefficients": {c: float(params[c]) for c in cols}}, indent=2))


def load_model() -> tuple[BinningProcess, pd.Series, list[str]]:
    with open(config.BINNING_PATH, "rb") as f:
        bp = pickle.load(f)
    m = json.loads(config.SCORECARD_PATH.read_text())
    cols = list(m["coefficients"])
    params = pd.Series({"const": m["intercept"], **m["coefficients"]})
    return bp, params, cols


def load_calibration() -> float:
    """Intercept shift saved by notebook 05 (0 if the model was not recalibrated)."""
    if config.CALIBRATION_PATH.exists():
        return float(json.loads(config.CALIBRATION_PATH.read_text())["intercept_shift"])
    return 0.0
