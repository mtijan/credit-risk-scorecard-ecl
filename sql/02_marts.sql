-- 02_marts.sql
-- Two modelling tables:
--   mart_application : matured 36-month loans with a final outcome (development + out-of-time)
--   mart_portfolio   : loans still outstanding at the end of the data (for ECL)
-- {dev_years}, {oot_years}, {good_status}, {bad_status}, {portfolio_status} are replaced by src/data.py.

-- Application-time characteristics, engineered once for both tables
CREATE OR REPLACE VIEW stg_features AS
SELECT
    l.*,
    (fico_range_low + fico_range_high) / 2                          AS fico,
    date_diff('month', earliest_cr_date, issue_date)                AS credit_history_months,
    loan_amnt / NULLIF(annual_inc, 0)                               AS loan_to_income,
    revol_bal / NULLIF(annual_inc, 0)                               AS revol_bal_to_income,
    CASE emp_length
        WHEN '< 1 year' THEN 0 WHEN '1 year' THEN 1 WHEN '10+ years' THEN 10
        ELSE TRY_CAST(regexp_extract(emp_length, '(\d+)', 1) AS INTEGER)
    END                                                             AS emp_length_years,
    CASE WHEN home_ownership IN ('MORTGAGE', 'RENT', 'OWN') THEN home_ownership ELSE 'OTHER' END
                                                                    AS home_ownership_grp,
    YEAR(issue_date)                                                AS issue_year
FROM stg_loans l;

-- Matured 36-month loans with a final outcome
CREATE OR REPLACE TABLE mart_application AS
SELECT
    *,
    CASE WHEN loan_status IN ({bad_status}) THEN 1 ELSE 0 END       AS bad,
    CASE WHEN issue_year IN ({oot_years}) THEN 'oot' ELSE 'dev' END AS sample,
    -- month of life in which a bad loan stopped paying (first missed instalment)
    CASE WHEN loan_status IN ({bad_status})
         THEN LEAST(GREATEST(COALESCE(date_diff('month', issue_date, last_pymnt_date), 0) + 1, 1), term)
    END                                                             AS default_month,
    -- realised net cash result of the loan for the lender
    total_pymnt - COALESCE(collection_recovery_fee, 0) - funded_amnt AS net_profit,
    -- loss given default on charged-off loans
    CASE WHEN loan_status IN ({bad_status}) AND funded_amnt - total_rec_prncp > 0
         THEN LEAST(GREATEST(1 - (COALESCE(recoveries, 0) - COALESCE(collection_recovery_fee, 0))
                                  / (funded_amnt - total_rec_prncp), 0), 1)
    END                                                             AS lgd,
    funded_amnt - total_rec_prncp                                   AS ead_at_default
FROM stg_features
WHERE term = 36
  AND application_type = 'Individual'
  AND issue_year IN ({dev_years}, {oot_years})
  AND loan_status IN ({good_status}, {bad_status});

-- Snapshot date = the last month in which any payment was recorded
CREATE OR REPLACE VIEW dim_snapshot AS
SELECT MAX(last_pymnt_date) AS snapshot_date FROM stg_loans;

-- Outstanding 36-month loans at the snapshot date
CREATE OR REPLACE TABLE mart_portfolio AS
SELECT
    f.*,
    s.snapshot_date,
    date_diff('month', f.issue_date, s.snapshot_date)                         AS age_months,
    GREATEST(f.term - date_diff('month', f.issue_date, s.snapshot_date), 1)   AS remaining_months
FROM stg_features f
CROSS JOIN dim_snapshot s
WHERE f.term = 36
  AND f.application_type = 'Individual'
  AND f.loan_status IN ({portfolio_status})
  AND f.out_prncp > 0;
