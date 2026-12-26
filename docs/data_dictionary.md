# Data dictionary

| Column | Layer | Meaning |
|---|---|---|
| txn_id | stg | Unique, deterministic transaction id (ordered by Time, then V1, V2) |
| file_row | stg | Row number in the source CSV (lineage) |
| Time | raw | Seconds since the first transaction (0 to 172,792, about 48 h). Not used as a model feature |
| V1-V28 | raw | Anonymised PCA components of the original card/transaction attributes |
| Amount | raw | Transaction amount |
| Class | raw | Label: 1 = fraud, 0 = normal |
| amount_is_zero | stg | True when Amount = 0 (rows kept, flagged) |
| log_amount | feature | ln(1 + Amount) |
| is_zero_amount | feature | 1 when Amount = 0 |
| is_micro_amount | feature | 1 when 0 < Amount <= 1 (card-testing style) |
| is_round_amount | feature | 1 when Amount has no cents |
| amount_cents | feature | Fractional part of Amount |
| hour_of_day | feature | floor(Time / 3600) mod 24: relative hour of the observation window, not a clock hour |
| secs_since_prev | feature | Seconds since the previous transaction (0 for same-second arrivals) |
| gap_avg_last10 | feature | Mean secs_since_prev over the previous 10 transactions |
| txns_last_60s / 600s / 3600s | feature | Transactions in the trailing 60 s / 10 min / 1 h window (causal: current and earlier only) |
| amount_sum_last_600s | feature | Sum of Amount over the trailing 10 minutes |
| amount_max_last_600s | feature | Largest Amount over the trailing 10 minutes |
| amount_vs_recent_avg | feature | Amount divided by the mean of the previous 100 transactions (1 if no history) |
| amount_z_recent | feature | Z-score of Amount against the previous 100 transactions (0 if undefined) |
| v_l2_norm | feature | Euclidean norm of V1-V28: overall distance from the 'average' transaction |
| n_extreme_v | feature | Number of V features with absolute value above 3 |
| v_abs_max | feature | Largest absolute value among V1-V28 |
| signal_score | feature | Composite: mean of signed z-scores of the 6 V features with the highest KS distance. Statistics fitted on the TRAIN split only |

Layers: `raw` = as delivered; `stg` = after cleaning (table `stg_transactions`); `feature` = built in `sql/02_features.sql` or `src/features.py`.

Tables in `data/fraud.duckdb`: `raw_transactions`, `stg_ranked`, `quarantine_duplicates`, `stg_transactions`, `features`.