"""EXTRACT: load the raw CSV into DuckDB as an untouched `raw_transactions` table.
Adds lineage columns (file_row, ingested_at, source_file). No cleaning happens here."""
import duckdb
from src.config import DB_PATH, RAW_CSV


def run():
    if not RAW_CSV.exists():
        raise FileNotFoundError(f"{RAW_CSV} not found. Download the Kaggle 'Credit Card Fraud Detection' CSV first.")
    con = duckdb.connect(str(DB_PATH))
    con.execute("""
        CREATE OR REPLACE TABLE raw_transactions AS
        SELECT row_number() OVER () AS file_row, *, current_timestamp AS ingested_at, ? AS source_file
        FROM read_csv_auto(?, header = true)
    """, [RAW_CSV.name, str(RAW_CSV)])
    n = con.execute("SELECT count(*) FROM raw_transactions").fetchone()[0]
    con.close()
    print(f"[extract] loaded {n:,} rows into raw_transactions")
    return n


if __name__ == "__main__":
    run()
