"""Discrimination, stability and calibration metrics used in credit scoring.

Convention: `y` = 1 for a bad loan (default), 0 for good. `score` is higher = safer,
`pd_` is the predicted probability of default.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def auc(y, pd_) -> float:
    return float(roc_auc_score(y, pd_))


def gini(y, pd_) -> float:
    """Gini = 2*AUC - 1: 0 = random ranking, 1 = perfect."""
    return 2 * auc(y, pd_) - 1


def ks(y, pd_) -> float:
    """Kolmogorov-Smirnov: largest gap between the cumulative bad and good distributions."""
    fpr, tpr, _ = roc_curve(y, pd_)
    return float(np.max(tpr - fpr))


def discrimination(y, pd_) -> dict:
    return {"AUC": auc(y, pd_), "Gini": gini(y, pd_), "KS": ks(y, pd_),
            "bad_rate": float(np.mean(y)), "n": int(len(y))}


def psi(expected, actual, bins=10, edges=None) -> float:
    """Population Stability Index between two score distributions.

    Bins are deciles of `expected` unless `edges` are given.
    PSI < 0.10 stable, 0.10-0.25 some shift, > 0.25 significant shift.
    """
    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)
    if edges is None:
        edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    edges = np.asarray(edges, dtype=float).copy()
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e = np.clip(e, 1e-6, None)
    a = np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_categorical(expected: pd.Series, actual: pd.Series) -> float:
    """PSI for a characteristic that is already binned (e.g. WoE values or bin labels)."""
    e = expected.value_counts(normalize=True)
    a = actual.value_counts(normalize=True)
    idx = e.index.union(a.index)
    e = e.reindex(idx).fillna(0).clip(lower=1e-6)
    a = a.reindex(idx).fillna(0).clip(lower=1e-6)
    return float(np.sum((a - e) * np.log(a / e)))


def calibration_table(y, pd_, bins=10) -> pd.DataFrame:
    """Predicted vs observed default rate by predicted-PD decile."""
    df = pd.DataFrame({"y": np.asarray(y), "pd": np.asarray(pd_)})
    df["bucket"] = pd.qcut(df["pd"], bins, duplicates="drop")
    out = df.groupby("bucket", observed=True).agg(n=("y", "size"), predicted_pd=("pd", "mean"),
                                                  observed_dr=("y", "mean"))
    return out


def hosmer_lemeshow_like(y, pd_, bins=10) -> float:
    """Mean absolute gap between predicted and observed default rate across deciles."""
    t = calibration_table(y, pd_, bins)
    return float((t["predicted_pd"] - t["observed_dr"]).abs().mean())
