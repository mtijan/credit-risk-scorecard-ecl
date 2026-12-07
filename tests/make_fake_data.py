"""Generate a small FAKE file with the same name, columns and formats as the Lending Club
`accepted_2007_to_2018Q4.csv`, for testing the pipeline only.

It includes the quirks of the real file: text dates ("Dec-2015"), " 36 months" terms,
"10+ years" employment lengths, missing values, and two summary rows at the end that
are not loans.

Usage: python tests/make_fake_data.py <output_folder> [n_loans]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(11)
SNAPSHOT = pd.Timestamp("2019-03-01")
PURPOSES = ["debt_consolidation", "credit_card", "home_improvement", "other", "major_purchase",
            "small_business", "car", "medical"]
GRADES = list("ABCDEFG")


def month_str(ts) -> str:
    return pd.Timestamp(ts).strftime("%b-%Y")


def amort_balance(p, r, inst, k):
    if r == 0:
        return max(p - inst * k, 0)
    return max(p * (1 + r) ** k - inst * ((1 + r) ** k - 1) / r, 0)


def main(out: Path, n: int = 40000) -> None:
    out.mkdir(parents=True, exist_ok=True)
    risk = rng.normal(size=n)  # latent risk, higher = riskier
    months = pd.date_range("2012-01-01", "2018-12-01", freq="MS")
    weights = np.linspace(1, 6, len(months))
    issue = rng.choice(months, n, p=weights / weights.sum())
    term = np.where(rng.random(n) < 0.78, 36, 60)

    fico_low = np.clip(np.round((705 - 25 * risk + rng.normal(0, 15, n)) / 5) * 5, 660, 845)
    annual_inc = np.round(np.exp(11.0 - 0.15 * risk + rng.normal(0, 0.45, n)), -2)
    dti = np.clip(18 + 4 * risk + rng.normal(0, 7, n), 0, 45).round(2)
    loan_amnt = np.clip(np.round(rng.lognormal(9.4, 0.6, n) / 25) * 25, 1000, 40000)
    inq = np.clip(rng.poisson(np.exp(-0.3 + 0.35 * risk)), 0, 8)
    revol_util = np.clip(50 + 12 * risk + rng.normal(0, 20, n), 0, 120).round(1)
    grade_idx = np.clip(np.round(2.2 + 1.3 * risk + rng.normal(0, 0.7, n)), 0, 6).astype(int)
    grade = np.array(GRADES)[grade_idx]
    sub_grade = [g + str(rng.integers(1, 6)) for g in grade]
    int_rate = np.round(6 + 4.2 * grade_idx + rng.normal(0, 0.6, n), 2)
    r_m = int_rate / 1200
    inst = np.round(loan_amnt * r_m / (1 - (1 + r_m) ** -term), 2)

    pd_life = 1 / (1 + np.exp(-(-1.9 + 0.75 * risk + 0.15 * (term == 60))))
    will_default = rng.random(n) < pd_life
    default_month = np.clip(rng.gamma(3.0, 4.5, n).astype(int) + 1, 1, term)
    age = ((SNAPSHOT.year - pd.DatetimeIndex(issue).year) * 12
           + (SNAPSHOT.month - pd.DatetimeIndex(issue).month)).to_numpy()

    status, out_prncp, total_pymnt, rec_prncp, recov, fee, last_pay = [], [], [], [], [], [], []
    for i in range(n):
        iss = pd.Timestamp(issue[i])
        if will_default[i] and default_month[i] <= age[i]:
            m = default_month[i]
            bal = amort_balance(loan_amnt[i], r_m[i], inst[i], m - 1)
            rp = loan_amnt[i] - bal
            rc = round(bal * rng.uniform(0, 0.2), 2)
            status.append("Charged Off"); out_prncp.append(0.0); rec_prncp.append(round(rp, 2))
            recov.append(rc); fee.append(round(rc * 0.18, 2))
            total_pymnt.append(round(inst[i] * (m - 1) + rc, 2))
            last_pay.append(month_str(iss + pd.DateOffset(months=m - 1)) if m > 1 else "")
        elif age[i] >= term[i]:
            status.append("Fully Paid"); out_prncp.append(0.0); rec_prncp.append(loan_amnt[i])
            recov.append(0.0); fee.append(0.0); total_pymnt.append(round(inst[i] * term[i], 2))
            last_pay.append(month_str(iss + pd.DateOffset(months=int(term[i]))))
        else:
            u = rng.random()
            s = ("Current" if u < 0.93 else "In Grace Period" if u < 0.95
                 else "Late (16-30 days)" if u < 0.965 else "Late (31-120 days)" if u < 0.995 else "Default")
            bal = amort_balance(loan_amnt[i], r_m[i], inst[i], age[i])
            status.append(s); out_prncp.append(round(bal, 2)); rec_prncp.append(round(loan_amnt[i] - bal, 2))
            recov.append(0.0); fee.append(0.0); total_pymnt.append(round(inst[i] * age[i], 2))
            last_pay.append(month_str(SNAPSHOT))

    earliest = [month_str(pd.Timestamp(issue[i]) - pd.DateOffset(months=int(m)))
                for i, m in enumerate(np.clip(rng.normal(190 - 25 * risk, 80, n), 36, 600))]
    emp = rng.choice(["< 1 year", "1 year", "2 years", "3 years", "5 years", "8 years", "10+ years", ""], n)

    def noisy(base, scale, lo=0, hi=None, nan_share=0.0):
        v = np.clip(base + rng.normal(0, scale, n), lo, hi)
        v = np.round(v)
        v[rng.random(n) < nan_share] = np.nan
        return v

    df = pd.DataFrame({
        "id": rng.choice(np.arange(10_000_000, 99_999_999), n, replace=False),
        "member_id": "", "loan_amnt": loan_amnt, "funded_amnt": loan_amnt,
        "term": [f" {t} months" for t in term], "int_rate": int_rate, "installment": inst,
        "grade": grade, "sub_grade": sub_grade, "emp_title": "", "emp_length": emp,
        "home_ownership": rng.choice(["MORTGAGE", "RENT", "OWN", "ANY"], n, p=[0.48, 0.40, 0.115, 0.005]),
        "annual_inc": annual_inc,
        "verification_status": rng.choice(["Not Verified", "Source Verified", "Verified"], n),
        "issue_d": [month_str(x) for x in issue], "loan_status": status,
        "purpose": rng.choice(PURPOSES, n, p=[0.55, 0.2, 0.06, 0.06, 0.03, 0.03, 0.04, 0.03]),
        "addr_state": rng.choice(["CA", "NY", "TX", "FL", "IL"], n),
        "application_type": "Individual", "dti": dti,
        "delinq_2yrs": noisy(0.3 + 0.2 * risk, 0.5), "earliest_cr_line": earliest,
        "fico_range_low": fico_low, "fico_range_high": fico_low + 4, "inq_last_6mths": inq,
        "mths_since_last_delinq": noisy(35, 20, 0, 150, 0.5), "mths_since_last_record": noisy(60, 25, 0, 130, 0.85),
        "open_acc": noisy(11, 4, 1), "pub_rec": noisy(0.2 + 0.1 * risk, 0.4),
        "revol_bal": np.round(rng.lognormal(9.3, 0.9, n)), "revol_util": revol_util,
        "total_acc": noisy(25, 10, 2), "mort_acc": noisy(1.6 - 0.4 * risk, 1.5),
        "pub_rec_bankruptcies": noisy(0.12 + 0.05 * risk, 0.3),
        "acc_open_past_24mths": noisy(4.5 + 1.2 * risk, 2.5), "bc_util": np.clip(revol_util + rng.normal(0, 10, n), 0, 130).round(1),
        "percent_bc_gt_75": np.clip(40 + 15 * risk + rng.normal(0, 25, n), 0, 100).round(1),
        "tot_cur_bal": np.round(rng.lognormal(11.5, 1.0, n)), "total_rev_hi_lim": np.round(rng.lognormal(10.2, 0.7, n)),
        "num_actv_rev_tl": noisy(6, 3), "mo_sin_old_rev_tl_op": noisy(180 - 20 * risk, 80, 3),
        "mths_since_recent_inq": noisy(7 - 2 * risk, 5, 0, None, 0.1), "num_tl_op_past_12m": noisy(2 + 0.6 * risk, 1.5),
        "avg_cur_bal": np.round(rng.lognormal(9.3, 1.0, n)), "bc_open_to_buy": np.round(rng.lognormal(8.5, 1.3, n)),
        "tot_hi_cred_lim": np.round(rng.lognormal(11.9, 0.9, n)), "pct_tl_nvr_dlq": np.clip(95 - 3 * risk + rng.normal(0, 5, n), 40, 100).round(1),
        "out_prncp": out_prncp, "total_pymnt": total_pymnt, "total_rec_prncp": rec_prncp,
        "recoveries": recov, "collection_recovery_fee": fee, "last_pymnt_d": last_pay,
    })
    df.loc[rng.random(n) < 0.002, "annual_inc"] = 0  # zero income, as in the real data
    df.loc[rng.random(n) < 0.001, "dti"] = -1
    path = out / "accepted_2007_to_2018Q4.csv"
    df.to_csv(path, index=False)
    with open(path, "a", encoding="utf-8") as f:  # summary rows found at the end of the real file
        f.write("Total amount funded in policy code 1: 1000000" + "," * (df.shape[1] - 1) + "\n")
        f.write("Total amount funded in policy code 2: 50000" + "," * (df.shape[1] - 1) + "\n")
    print(f"Fake data written to {path} ({n} loans)")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 40000)
