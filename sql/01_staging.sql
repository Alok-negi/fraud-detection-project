-- CLEAN / TRANSFORM: raw_transactions -> stg_transactions (+ quarantine_duplicates)
-- Rule 1: rows identical in ALL 31 data columns (including Time to the second) are duplicate records.
--         The first occurrence is kept; the later copies go to quarantine (never silently deleted).
-- Rule 2: rows with Amount = 0 are KEPT and flagged (some are fraud: card-testing style).
-- Rule 3: enforce types and give every kept row a deterministic txn_id (ties in Time broken by V1, V2).
CREATE OR REPLACE TABLE stg_ranked AS
SELECT *, row_number() OVER (PARTITION BY Time, {VCOLS}, Amount, Class ORDER BY file_row) AS dup_rank
FROM raw_transactions;

CREATE OR REPLACE TABLE quarantine_duplicates AS
SELECT file_row, Time, {VCOLS}, Amount, Class, 'exact_duplicate' AS reason
FROM stg_ranked WHERE dup_rank > 1;

CREATE OR REPLACE TABLE stg_transactions AS
SELECT row_number() OVER (ORDER BY Time, V1, V2)            AS txn_id,
       file_row,
       CAST(Time AS DOUBLE)                                 AS Time,
       {VCOLS},
       CAST(Amount AS DOUBLE)                               AS Amount,
       CAST(Class AS TINYINT)                               AS Class,
       (Amount = 0)                                         AS amount_is_zero
FROM stg_ranked WHERE dup_rank = 1
ORDER BY txn_id;
