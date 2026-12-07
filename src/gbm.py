"""Challenger model: LightGBM with monotonic constraints and SHAP explanations.

Monotonic constraints force the model to agree with credit logic (e.g. a higher FICO can
never increase the predicted risk), which keeps it explainable to credit committees and
regulators. SHAP values come from LightGBM's built-in TreeSHAP (`pred_contrib=True`).
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config

# +1: risk increases with the value, -1: risk decreases, 0: no constraint
MONOTONE = {
    "fico": -1, "annual_inc": -1, "dti": +1, "inq_last_6mths": +1, "revol_util": +1,
    "bc_util": +1, "loan_to_income": +1, "acc_open_past_24mths": +1, "num_tl_op_past_12m": +1,
    "credit_history_months": -1, "mort_acc": -1, "mo_sin_old_rev_tl_op": -1,
    "percent_bc_gt_75": +1, "delinq_2yrs": +1, "pub_rec_bankruptcies": +1,
}

PARAMS = dict(
    objective="binary", learning_rate=0.03, num_leaves=31, min_child_samples=200,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
    n_estimators=3000, random_state=config.SEED, verbose=-1,
)


def prepare(df: pd.DataFrame, numeric: list[str], categorical: list[str]) -> pd.DataFrame:
    """Model matrix. Call it once on the full table and slice afterwards, so every split
    shares the same category codes."""
    X = df[numeric + categorical].copy()
    for c in categorical:
        X[c] = X[c].astype("category")
    return X


def fit(X_train, y_train, X_valid, y_valid, monotone: bool = True) -> lgb.LGBMClassifier:
    """Fit with early stopping on (X_valid, y_valid). monotone=False drops the constraints
    (used once, to measure what the constraints cost in accuracy)."""
    extra = {}
    if monotone:
        extra = dict(monotone_constraints=[MONOTONE.get(c, 0) for c in X_train.columns],
                     monotone_constraints_method="advanced")
    model = lgb.LGBMClassifier(**PARAMS, **extra)
    model.fit(X_train, y_train, eval_X=(X_valid,), eval_y=(y_valid,), eval_metric="auc",
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def predict_pd(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def shap_values(model, X) -> pd.DataFrame:
    """Per-loan contribution of each characteristic to the log-odds of default."""
    contrib = model.predict(X, pred_contrib=True)
    return pd.DataFrame(contrib[:, :-1], columns=X.columns, index=X.index)


def reason_codes(shap: pd.DataFrame, n: int = 3) -> pd.Series:
    """Top characteristics pushing each applicant's risk up (adverse-action style reasons)."""
    top = np.argsort(-shap.to_numpy(), axis=1)[:, :n]
    cols = np.array(shap.columns)
    return pd.Series([", ".join(cols[r]) for r in top], index=shap.index)
