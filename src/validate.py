"""DATA VALIDATION: explicit, testable checks that run on the raw table and again on the cleaned table.
CRITICAL failures stop the pipeline. WARN/INFO results are written to the data-quality report."""
import json
import duckdb
from src.config import EXPECTED_COLUMNS, META_COLUMNS, V_COLS, REPORTS


class DataValidationError(RuntimeError):
    pass


def _res(name, severity, passed, detail):
    return {"check": name, "severity": severity, "passed": bool(passed), "detail": detail}


def _q(con, sql):
    return con.execute(sql).fetchone()[0]


def validate_raw(con, table="raw_transactions"):
    r = []
    cols = [c[0] for c in con.execute(f"DESCRIBE {table}").fetchall()]
    types = {c[0]: c[1] for c in con.execute(f"DESCRIBE {table}").fetchall()}
    data_cols = [c for c in cols if c not in META_COLUMNS]
    missing, extra = sorted(set(EXPECTED_COLUMNS) - set(data_cols)), sorted(set(data_cols) - set(EXPECTED_COLUMNS))
    r.append(_res("schema_columns", "CRITICAL", not missing and not extra, f"missing={missing} unexpected={extra}"))
    if missing:                                   # cannot run the other checks safely
        return r
    non_numeric = [c for c in EXPECTED_COLUMNS if not any(t in types[c] for t in ("INT", "DOUBLE", "FLOAT", "DECIMAL"))]
    r.append(_res("numeric_types", "CRITICAL", not non_numeric, f"non-numeric columns: {non_numeric}"))
    n = _q(con, f"SELECT count(*) FROM {table}")
    r.append(_res("row_count_in_expected_range", "WARN", 200_000 <= n <= 400_000, f"rows={n:,} (expected 200k-400k)"))
    null_expr = " + ".join(f"({'count(*)'} - count({c}))" for c in EXPECTED_COLUMNS)
    nulls = _q(con, f"SELECT {null_expr} FROM {table}")
    r.append(_res("no_nulls", "CRITICAL", nulls == 0, f"null cells={nulls}"))
    if non_numeric or nulls:
        return r
    bad_cls = _q(con, f"SELECT count(*) FROM {table} WHERE Class NOT IN (0, 1)")
    r.append(_res("class_is_binary", "CRITICAL", bad_cls == 0, f"rows with Class not in (0,1): {bad_cls}"))
    r.append(_res("amount_non_negative", "CRITICAL", _q(con, f"SELECT min(Amount) FROM {table}") >= 0,
                  f"min Amount={_q(con, f'SELECT min(Amount) FROM {table}')}"))
    r.append(_res("time_non_negative", "CRITICAL", _q(con, f"SELECT min(Time) FROM {table}") >= 0, "Time >= 0"))
    unsorted = _q(con, f"""SELECT count(*) FROM (SELECT Time, lag(Time) OVER (ORDER BY file_row) AS p FROM {table})
                           WHERE p IS NOT NULL AND Time < p""")
    r.append(_res("time_sorted_in_file_order", "CRITICAL", unsorted == 0, f"out-of-order rows={unsorted}"))
    nonfinite = _q(con, f"SELECT count(*) FROM {table} WHERE " + " OR ".join(f"NOT isfinite({c})" for c in EXPECTED_COLUMNS))
    r.append(_res("all_values_finite", "CRITICAL", nonfinite == 0, f"rows with NaN/inf={nonfinite}"))
    rate = _q(con, f"SELECT avg(Class) FROM {table}")
    r.append(_res("fraud_rate_plausible", "WARN", 0.0005 <= rate <= 0.01, f"fraud rate={rate:.4%} (expected 0.05%-1%)"))
    dups = _q(con, f"SELECT count(*) - count(DISTINCT ({', '.join(EXPECTED_COLUMNS)})) FROM {table}")
    r.append(_res("no_exact_duplicate_rows", "WARN", dups == 0, f"extra duplicate copies={dups:,} (handled in cleaning)"))
    zero = _q(con, f"SELECT count(*) FROM {table} WHERE Amount = 0")
    r.append(_res("zero_amount_rows", "INFO", True, f"Amount = 0 rows={zero:,} (kept and flagged)"))
    off = [c for c in V_COLS if abs(_q(con, f"SELECT avg({c}) FROM {table}")) > 0.5]
    r.append(_res("pca_features_centered", "WARN", not off, f"V columns with |mean|>0.5: {off}"))
    q999 = _q(con, f"SELECT quantile_cont(Amount, 0.999) FROM {table}")
    mx = _q(con, f"SELECT max(Amount) FROM {table}")
    r.append(_res("amount_extremes", "INFO", True, f"99.9th pct={q999:,.0f}, max={mx:,.0f} (kept; tree models are robust)"))
    return r


def validate_staging(con, raw="raw_transactions", stg="stg_transactions", quar="quarantine_duplicates"):
    r = []
    n_raw, n_stg, n_q = (_q(con, f"SELECT count(*) FROM {t}") for t in (raw, stg, quar))
    r.append(_res("row_reconciliation", "CRITICAL", n_raw == n_stg + n_q, f"raw {n_raw:,} = staging {n_stg:,} + quarantined {n_q:,}"))
    f_raw, f_stg, f_q = (_q(con, f"SELECT sum(Class) FROM {t}") for t in (raw, stg, quar))
    r.append(_res("fraud_reconciliation", "CRITICAL", f_raw == f_stg + f_q, f"raw {f_raw} = staging {f_stg} + quarantined {f_q}"))
    dups = _q(con, f"SELECT count(*) - count(DISTINCT ({', '.join(EXPECTED_COLUMNS)})) FROM {stg}")
    r.append(_res("staging_has_no_duplicates", "CRITICAL", dups == 0, f"duplicate rows left={dups}"))
    ids = con.execute(f"SELECT count(*), count(DISTINCT txn_id), min(txn_id), max(txn_id) FROM {stg}").fetchone()
    r.append(_res("txn_id_unique_and_contiguous", "CRITICAL", ids[0] == ids[1] and ids[2] == 1 and ids[3] == ids[0], f"rows={ids[0]:,} distinct={ids[1]:,} range={ids[2]}-{ids[3]}"))
    bad = _q(con, f"SELECT count(*) FROM (SELECT Time, lag(Time) OVER (ORDER BY txn_id) AS p FROM {stg}) WHERE p IS NOT NULL AND Time < p")
    r.append(_res("staging_sorted_by_time", "CRITICAL", bad == 0, f"out-of-order rows={bad}"))
    types = {c[0]: c[1] for c in con.execute(f"DESCRIBE {stg}").fetchall()}
    r.append(_res("staging_types", "CRITICAL", types["Class"] == "TINYINT" and types["Amount"] == "DOUBLE", f"Class={types['Class']} Amount={types['Amount']}"))
    return r


def write_report(sections: dict, out_dir=REPORTS):
    out_dir.mkdir(exist_ok=True, parents=True)
    (out_dir / "data_quality_report.json").write_text(json.dumps(sections, indent=1))
    lines = ["# Data quality report", "", "Generated by `src/validate.py` on every pipeline run.", ""]
    for sec, results in sections.items():
        lines += [f"## {sec}", "", "| Check | Severity | Result | Detail |", "|---|---|---|---|"]
        for x in results:
            lines.append(f"| {x['check']} | {x['severity']} | {'PASS' if x['passed'] else 'FAIL'} | {x['detail']} |")
        lines.append("")
    (out_dir / "data_quality_report.md").write_text("\n".join(lines))


def enforce(results):
    failed = [x for x in results if x["severity"] == "CRITICAL" and not x["passed"]]
    if failed:
        raise DataValidationError("; ".join(f"{x['check']}: {x['detail']}" for x in failed))
