-- FEATURE ENGINEERING (reads stg_transactions, writes features).
-- Every rolling feature is CAUSAL: it uses only the current and earlier transactions.
-- ts_key = Time + txn_id * 1e-7 gives each transaction a unique, increasing timestamp, so RANGE windows
-- never include later transactions that happened in the same second (no look-ahead).
CREATE OR REPLACE TABLE features AS
WITH base AS (
    SELECT *,
           Time + txn_id * 1e-7                                  AS ts_key,
           coalesce(Time - lag(Time) OVER (ORDER BY txn_id), 0)  AS secs_since_prev
    FROM stg_transactions
)
SELECT
    txn_id, Time, {VCOLS}, Amount, Class,

    -- amount features (EDA: fraud skews to micro / zero amounts, long tail)
    ln(1 + Amount)                                                         AS log_amount,
    CAST(amount_is_zero AS INTEGER)                                        AS is_zero_amount,
    CASE WHEN Amount > 0 AND Amount <= 1 THEN 1 ELSE 0 END                 AS is_micro_amount,
    CASE WHEN Amount = floor(Amount) THEN 1 ELSE 0 END                     AS is_round_amount,
    Amount - floor(Amount)                                                 AS amount_cents,

    -- time feature (relative hour of the observation window; see README caveat)
    CAST(floor(Time / 3600) AS INTEGER) % 24                               AS hour_of_day,

    -- velocity features (EDA: 56% of transactions share a second with the previous one)
    secs_since_prev,
    coalesce(avg(secs_since_prev) OVER (ORDER BY txn_id ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING), 0) AS gap_avg_last10,
    count(*) OVER (ORDER BY ts_key RANGE BETWEEN 60   PRECEDING AND CURRENT ROW) AS txns_last_60s,
    count(*) OVER (ORDER BY ts_key RANGE BETWEEN 600  PRECEDING AND CURRENT ROW) AS txns_last_600s,
    count(*) OVER (ORDER BY ts_key RANGE BETWEEN 3600 PRECEDING AND CURRENT ROW) AS txns_last_3600s,
    sum(Amount) OVER (ORDER BY ts_key RANGE BETWEEN 600 PRECEDING AND CURRENT ROW) AS amount_sum_last_600s,
    max(Amount) OVER (ORDER BY ts_key RANGE BETWEEN 600 PRECEDING AND CURRENT ROW) AS amount_max_last_600s,

    -- amount relative to recent behaviour (previous 100 transactions only)
    coalesce(Amount / nullif(avg(Amount) OVER (ORDER BY txn_id ROWS BETWEEN 100 PRECEDING AND 1 PRECEDING), 0), 1) AS amount_vs_recent_avg,
    coalesce((Amount - avg(Amount) OVER (ORDER BY txn_id ROWS BETWEEN 100 PRECEDING AND 1 PRECEDING))
             / nullif(stddev_samp(Amount) OVER (ORDER BY txn_id ROWS BETWEEN 100 PRECEDING AND 1 PRECEDING), 0), 0) AS amount_z_recent,

    -- aggregates over the anonymised PCA features (how far from "normal" overall)
    sqrt({V_SUM_SQUARES})                                                  AS v_l2_norm,
    {V_N_EXTREME}                                                          AS n_extreme_v,
    {V_ABS_MAX}                                                            AS v_abs_max
FROM base
ORDER BY txn_id;
