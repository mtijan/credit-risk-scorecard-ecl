# Credit Risk Scorecard & ECL (PSAK 71 / IFRS 9)

An application scorecard built the way banks build them (WoE binning, logistic regression, points), challenged by a monotonic LightGBM model, monitored for drift, turned into a cut-off and risk grades, and used to calculate **expected credit loss** for the loans on the book.

> **Business questions**
> 1. *Approval:* which applicants should the bank lend to, and at what score should it stop?
> 2. *Provisioning:* how much ECL must be reserved for the outstanding portfolio under PSAK 71 / IFRS 9?

Data: [Lending Club accepted loans 2007–2018Q4](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (2.26 million loans, 151 columns).

---

## Results

545,779 finished 36-month loans for development (2013–2014) and out-of-time validation (2015); 529,497 outstanding loans (USD 4.02 bn) as the ECL portfolio at March 2019.

**Model performance (Gini; higher = better ranking)**

| | Test 2013–2014 | Out-of-time 2015 | Source |
|---|---|---|---|
| FICO alone | 0.194 | 0.203 | `03` |
| Lending Club sub-grade (benchmark) | 0.315 | 0.357 | `03` |
| **Scorecard** (12 characteristics, points) | **0.324** | **0.339** | `03` |
| LightGBM challenger, monotonic | 0.367 | 0.381 (+0.042, 95% CI +0.039 to +0.045) | `04` |
| LightGBM, unconstrained | 0.371 | 0.383 | `04` |

**Business results**

| | Value | Source |
|---|---|---|
| PD level on 2015 before / after recalibration | 13.6% / 14.9% (observed 14.9%) | `05` |
| Score PSI, latest quarter (2018Q4) | 0.108 (amber); max CSI 0.31 (`percent_bc_gt_75`) | `05` |
| Profit on 2015 applicants, approve everyone | USD 45.6 m | `06` |
| Decline grade E (calibrated PD > 25%) | USD 56.1 m (**+23%**), 89% approved, bad rate 14.9% → 13.1% | `06` |
| Cut-off chosen on 2013–2014, applied to 2015 | USD 50.5 m (+11%) | `06` |
| Challenger vs scorecard at 80% approval | 812 fewer bads, **+USD 3.8 m** profit | `04` |
| ECL, probability-weighted | **USD 266.5 m, coverage 6.6%** | `07` |
| Coverage by stage (1 / 2 / 3) | 4.6% / 16.4% / 88.4% | `07` |
| 12-month PD backtest, outstanding loans (observed / predicted) | 1.27 → post-model adjustment ×1.27 | `07` |

**Key findings**
- **Right-censoring and leakage were the first traps.** Only 12–72% of 2016–2018 loans have finished, so they are kept out of development. Leaking payment columns reach a Gini of 1.000 against 0.19 for FICO (`01`).
- **A data-collection change, not a population change.** Six bureau fields are empty for every loan issued before September 2012. Including 2012 made the monitoring report flag a false shift (CSI 0.84), so development starts in 2013 (`01`, `05`).
- **The scorecard beats Lending Club's own grade on 2013–2014 and trails it on 2015** (0.339 vs 0.357), when Lending Club's grade improved. It ranks consistently across periods (Gini 0.325 / 0.324 / 0.339) but under-predicted the riskier 2015 cohort by 9%, which recalibration fixes without changing the ranking (`03`, `05`).
- **Monotonic constraints are almost free.** They cost 0.002 Gini, so the challenger stays consistent with credit logic and explainable with SHAP, while ranking 0.042 Gini better than the scorecard (`04`).
- **The population drifted towards lower card utilisation from 2017Q4** (share of applicants with few highly used cards 20.5% → 44.1%), consistent with Lending Club tightening its policy. The model still ranks on the new vintages (proxy Gini 0.33) (`05`).
- **Lending Club's grade-E price does not cover its risk:** a 30% default rate against a 14.9% average rate, a −3.1% return on amount funded after costs. Grades A–C earn +2.0% to +2.5%, and D breaks even (`06`).
- **A profit-optimal cut-off chosen in hindsight overstates the gain** (+30% vs +11% out-of-time), because the optimum moves with vintage risk. Rules should be set on calibrated PD, not on raw score (`06`).
- **The PD backtest caught a prepayment bias.** Among loans still outstanding, defaults run 27% above the formula's prediction, because loans repaid early leave the book. Without the adjustment, Stage 1–2 provisions would be about a fifth too low (`07`).
- **Stage 3 is 2.3% of the balance but 30% of the ECL.** LGD is 88.6% and almost flat across grades, so PD drives the provision. PD ×1.2 adds 13% to ECL, LGD ×1.1 adds 10% (`07`).

**Recommendations** (what to change → expected impact → confidence)
1. Decline applicants with calibrated PD above 25% (grade E) → about +23% realised profit on the 2015 cohort, bad rate −1.8 pp, 11% fewer approvals → **medium–high**: E loses money in every view of the data, and the rule is in PD so it survives recalibration. Lending Club's declined applicants are not in the data, so test it on part of the flow first.
2. Keep the scorecard as champion and run the LightGBM challenger in parallel, first as a second opinion in the grey zone around the cut-off → up to USD 3.8 m more profit at the same approval rate (2015 cohort) → **medium**: the uplift is statistically clear, but promotion needs model validation and reason-code governance.
3. Recalibrate the PD level every year on the latest finished vintage, review the bins of the two drifting utilisation characteristics, and redevelop once the 2016 vintage has matured → keeps pricing, cut-offs and ECL correct as the population moves → **high** for recalibration (tested on 2015), **medium** for the rest.
4. For PSAK 71: keep the prepayment post-model adjustment, and document the Stage 3 treatment of the 31–120 days bucket and the scenario weights as key judgements → ECL USD 266.5 m (6.6%), with a stressed range of USD 199–371 m → **medium**: the 12-month PD is backtested; the lifetime ECL cannot be, because later losses are not in the data.

---

## Approach

| Step | Notebook | What it does |
|---|---|---|
| 1. Data & target | `01_data_and_target.ipynb` | Raw CSV → DuckDB with SQL (`sql/`). Shows why only finished loans can be used (right-censoring), defines bad = charged off / default, sets the sample design, removes columns that leak the future, vintage curves and the default timing curve. |
| 2. Binning | `02_binning_woe_iv.ipynb` | Monotonic optimal binning (`optbinning`) on train only, WoE and Information Value, correlation filter, stability of each bin's risk ranking on the out-of-time year. |
| 3. Scorecard | `03_scorecard.ipynb` | Logistic regression on WoE with backward elimination (sign and p-value), VIF, scaling to points (600 at 50:1 odds, PDO 20). Gini/KS on train, test and out-of-time, benchmarked against Lending Club's own grade. Gains table, calibration, reason codes. |
| 4. Challenger | `04_challenger_gbm.ipynb` | LightGBM with monotonic constraints, with and without constraints. Bootstrap confidence interval on the Gini uplift, swap-set analysis, SHAP importance, dependence and reason codes. Champion / challenger decision. |
| 5. Monitoring | `05_monitoring.ipynb` | Score PSI by quarter of issue 2013–2018, CSI per characteristic, Gini and calibration by vintage, early-performance proxy for recent vintages, recalibration of the PD level, traffic-light summary. |
| 6. Strategy | `06_cutoff_strategy.ipynb` | Realised profit of every loan after funding and servicing cost, strategy curve, profit-maximising cut-off and its robustness across periods, comparison with Lending Club's grade as a decline rule, risk grades A–E by PD. |
| 7. ECL | `07_ecl_psak71.ipynb` | Staging by days past due, lifetime PD spread with the default timing curve and conditioned on survival, LGD from recoveries, EAD from the amortisation schedule, discounting at the effective interest rate, 12-month PD backtest and a prepayment adjustment, three weighted macro scenarios, sensitivity table. |

**Sample design**

```
issued:   2013 ---- 2014 | 2015 | 2016 ---- 2017 ---- 2018 | reporting date (Q1 2019)
          development (train/test) | OOT  | still running: monitoring and ECL portfolio
```

Only 36-month individual loans are used, so that "lifetime" means the same thing for every loan and every loan in the development and out-of-time samples has a final outcome.

### Honest limitations
- **Lending Club is a US peer-to-peer lender, not an Indonesian bank.** The method is what a bank uses; the numbers do not transfer to an Indonesian portfolio.
- **Only approved loans are in the data.** The model never saw applicants Lending Club declined (no reject inference), so the cut-off analysis says which approved loans should have been declined, not how a new applicant population would behave.
- **ECL assumptions are illustrative:** Stage 2 PD floors, macro scenario multipliers and weights, the funding cost, and the 31–120 days bucket treated as Stage 3 are set in `src/config.py` and shown with a sensitivity table. There are no macroeconomic variables in the data, and the portfolio's later losses cannot be observed, so the ECL itself cannot be backtested; only the 12-month PD is.
- Characteristics are the ones in the file. A bank would add its own data (account behaviour, SLIK OJK bureau history), which usually adds more than the choice of algorithm.

---

## Run it

**1. Get the data**: download `accepted_2007_to_2018Q4.csv` (1.6 GB) and put it in `data/raw/`.
- Kaggle: [wordsforthewise/lending-club](https://www.kaggle.com/datasets/wordsforthewise/lending-club) (free account; the file is inside `accepted_2007_to_2018Q4.csv.gz`).
- Or without an account, from the Hugging Face mirror (the results above were produced from this copy):
```bash
curl -L -o data/raw/accepted_2007_to_2018Q4.csv https://huggingface.co/datasets/codesignal/lending-club-loan-accepted/resolve/main/accepted_2007_to_2018Q4.csv
```

**2. Set up Python** (3.10+):
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**3. Run the notebooks in order** (`notebooks/01_…` to `07_…`). Each one saves what the next needs in `data/processed/` and its charts in `reports/figures/`.

**Test without the real data:** `python tests/smoke_test.py` builds a small fake file with the same columns and formats and runs every notebook end to end in a temporary folder.

---

## Project structure

```
├── sql/
│   ├── 01_staging.sql        raw CSV -> typed table (safe casts, summary rows removed)
│   └── 02_marts.sql          application features, development/OOT mart, outstanding portfolio
├── src/
│   ├── config.py             paths, sample design, scaling, ECL assumptions
│   ├── data.py               build database, load modelling tables
│   ├── scorecard.py          binning, WoE, stepwise logistic regression, points, reason codes
│   ├── gbm.py                LightGBM challenger, SHAP, reason codes
│   ├── metrics.py            Gini, KS, PSI/CSI, calibration
│   ├── strategy.py           gains table, risk grades, cut-off curve, profit
│   ├── ecl.py                timing curve, marginal PD, EAD, scenario-weighted ECL
│   └── plotting.py           chart style
├── notebooks/                01–07, one per step
├── reports/figures/          charts saved by the notebooks
└── tests/                    fake-data generator + end-to-end smoke test
```

Tools: Python (pandas, statsmodels, optbinning, LightGBM, scikit-learn), SQL (DuckDB), matplotlib.
