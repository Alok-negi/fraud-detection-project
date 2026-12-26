"""TRANSFORM: run the staging SQL, then validate the result (reconciliation checks)."""
import duckdb
from src.config import DB_PATH, sql
from src.validate import validate_staging, enforce


def run():
    con = duckdb.connect(str(DB_PATH))
    con.execute(sql("01_staging.sql"))
    results = validate_staging(con)
    n_stg, f_stg = con.execute("SELECT count(*), sum(Class) FROM stg_transactions").fetchone()
    n_q, f_q = con.execute("SELECT count(*), sum(Class) FROM quarantine_duplicates").fetchone()
    con.close()
    print(f"[clean] staging {n_stg:,} rows ({int(f_stg)} fraud); quarantined {n_q:,} duplicates ({int(f_q or 0)} fraud)")
    return results


if __name__ == "__main__":
    enforce(run())
