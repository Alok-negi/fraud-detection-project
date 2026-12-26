"""Run the whole pipeline: extract -> validate -> clean -> validate -> features -> train.
Usage: python run_pipeline.py [--eda]     (--eda also rebuilds and executes the EDA notebook)"""
import sys, duckdb
from src import etl_extract, etl_clean, features, train
from src.config import DB_PATH
from src.validate import validate_raw, write_report, enforce


def main():
    etl_extract.run()
    con = duckdb.connect(str(DB_PATH), read_only=True); raw = validate_raw(con); con.close()
    write_report({"1. Raw data (after extract)": raw}); enforce(raw)          # stop here if raw data is broken
    stg = etl_clean.run()
    write_report({"1. Raw data (after extract)": raw, "2. Staging data (after cleaning)": stg}); enforce(stg)
    print("[validate] all CRITICAL checks passed; report in reports/data_quality_report.md")
    features.run()
    train.run()
    if "--eda" in sys.argv:
        import subprocess; subprocess.run([sys.executable, "notebooks/_build_eda_notebook.py"], check=True)
    print("[done] see reports/ and README.md")


if __name__ == "__main__":
    main()
