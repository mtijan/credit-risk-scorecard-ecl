-- 01_staging.sql
-- Load the raw Lending Club file (all columns as text, so one bad row cannot break the
-- load), then cast the columns this project uses into a typed table.
-- {raw_file} is replaced by src/data.py.

CREATE OR REPLACE TABLE raw_loans AS
SELECT *
FROM read_csv('{raw_file}', header = true, all_varchar = true, quote = '"', escape = '"');

CREATE OR REPLACE TABLE stg_loans AS
SELECT
    TRY_CAST(id AS BIGINT)                                   AS loan_id,
    TRY_CAST(loan_amnt AS DOUBLE)                            AS loan_amnt,
    TRY_CAST(funded_amnt AS DOUBLE)                          AS funded_amnt,
    TRY_CAST(trim(replace(term, 'months', '')) AS INTEGER)   AS term,
    TRY_CAST(int_rate AS DOUBLE) / 100                       AS int_rate,
    TRY_CAST(installment AS DOUBLE)                          AS installment,
    grade,
    sub_grade,
    emp_length,
    home_ownership,
    TRY_CAST(annual_inc AS DOUBLE)                           AS annual_inc,
    verification_status,
    CAST(try_strptime(issue_d, '%b-%Y') AS DATE)             AS issue_date,
    loan_status,
    purpose,
    addr_state,
    application_type,
    TRY_CAST(dti AS DOUBLE)                                  AS dti,
    TRY_CAST(delinq_2yrs AS DOUBLE)                          AS delinq_2yrs,
    CAST(try_strptime(earliest_cr_line, '%b-%Y') AS DATE)    AS earliest_cr_date,
    TRY_CAST(fico_range_low AS DOUBLE)                       AS fico_range_low,
    TRY_CAST(fico_range_high AS DOUBLE)                      AS fico_range_high,
    TRY_CAST(inq_last_6mths AS DOUBLE)                       AS inq_last_6mths,
    TRY_CAST(mths_since_last_delinq AS DOUBLE)               AS mths_since_last_delinq,
    TRY_CAST(mths_since_last_record AS DOUBLE)               AS mths_since_last_record,
    TRY_CAST(open_acc AS DOUBLE)                             AS open_acc,
    TRY_CAST(pub_rec AS DOUBLE)                              AS pub_rec,
    TRY_CAST(revol_bal AS DOUBLE)                            AS revol_bal,
    TRY_CAST(revol_util AS DOUBLE)                           AS revol_util,
    TRY_CAST(total_acc AS DOUBLE)                            AS total_acc,
    TRY_CAST(mort_acc AS DOUBLE)                             AS mort_acc,
    TRY_CAST(pub_rec_bankruptcies AS DOUBLE)                 AS pub_rec_bankruptcies,
    TRY_CAST(acc_open_past_24mths AS DOUBLE)                 AS acc_open_past_24mths,
    TRY_CAST(bc_util AS DOUBLE)                              AS bc_util,
    TRY_CAST(percent_bc_gt_75 AS DOUBLE)                     AS percent_bc_gt_75,
    TRY_CAST(tot_cur_bal AS DOUBLE)                          AS tot_cur_bal,
    TRY_CAST(total_rev_hi_lim AS DOUBLE)                     AS total_rev_hi_lim,
    TRY_CAST(num_actv_rev_tl AS DOUBLE)                      AS num_actv_rev_tl,
    TRY_CAST(mo_sin_old_rev_tl_op AS DOUBLE)                 AS mo_sin_old_rev_tl_op,
    TRY_CAST(mths_since_recent_inq AS DOUBLE)                AS mths_since_recent_inq,
    TRY_CAST(num_tl_op_past_12m AS DOUBLE)                   AS num_tl_op_past_12m,
    TRY_CAST(avg_cur_bal AS DOUBLE)                          AS avg_cur_bal,
    TRY_CAST(bc_open_to_buy AS DOUBLE)                       AS bc_open_to_buy,
    TRY_CAST(tot_hi_cred_lim AS DOUBLE)                      AS tot_hi_cred_lim,
    TRY_CAST(pct_tl_nvr_dlq AS DOUBLE)                       AS pct_tl_nvr_dlq,
    -- outcome columns: used only to define the target, LGD and realised profit, never as inputs
    TRY_CAST(out_prncp AS DOUBLE)                            AS out_prncp,
    TRY_CAST(total_pymnt AS DOUBLE)                          AS total_pymnt,
    TRY_CAST(total_rec_prncp AS DOUBLE)                      AS total_rec_prncp,
    TRY_CAST(recoveries AS DOUBLE)                           AS recoveries,
    TRY_CAST(collection_recovery_fee AS DOUBLE)              AS collection_recovery_fee,
    CAST(try_strptime(last_pymnt_d, '%b-%Y') AS DATE)        AS last_pymnt_date
FROM raw_loans
WHERE TRY_CAST(id AS BIGINT) IS NOT NULL
  AND try_strptime(issue_d, '%b-%Y') IS NOT NULL;

DROP TABLE raw_loans;
