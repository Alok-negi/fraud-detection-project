"""Unit tests: the validation layer must catch bad data, not just pass good data."""
import duckdb
import pytest
from src.config import EXPECTED_COLUMNS, V_COLS
from src.validate import validate_raw, enforce, DataValidationError


def make_table(rows, drop=None):
    con = duckdb.connect()
    cols = [c for c in EXPECTED_COLUMNS if c != drop]
    ddl = ", ".join(f"{c} DOUBLE" for c in cols)
    con.execute(f"CREATE TABLE raw_transactions (file_row BIGINT, {ddl})")
    for i, row in enumerate(rows):
        base = {c: 0.0 for c in cols}; base.update({k: v for k, v in row.items() if k in base})
        con.execute("INSERT INTO raw_transactions VALUES (" + ",".join(["?"] * (len(cols) + 1)) + ")",
                    [i + 1] + [base[c] for c in cols])
    return con


def good_rows(n=5):
    return [{"Time": float(i), "Amount": 10.0 + i, "Class": 0.0, "V1": 0.1 * i} for i in range(n)]


def failed(results):
    return {x["check"] for x in results if not x["passed"] and x["severity"] == "CRITICAL"}


def test_clean_data_passes_critical_checks():
    assert failed(validate_raw(make_table(good_rows()))) == set()


def test_negative_amount_is_caught():
    rows = good_rows(); rows[2]["Amount"] = -5.0
    assert "amount_non_negative" in failed(validate_raw(make_table(rows)))


def test_bad_class_label_is_caught():
    rows = good_rows(); rows[1]["Class"] = 2.0
    assert "class_is_binary" in failed(validate_raw(make_table(rows)))


def test_time_going_backwards_is_caught():
    rows = good_rows(); rows[3]["Time"] = 0.5
    assert "time_sorted_in_file_order" in failed(validate_raw(make_table(rows)))


def test_missing_column_is_caught():
    res = validate_raw(make_table(good_rows(), drop="V28"))
    assert "schema_columns" in failed(res)


def test_null_is_caught():
    con = make_table(good_rows())
    con.execute("UPDATE raw_transactions SET Amount = NULL WHERE file_row = 2")
    assert "no_nulls" in failed(validate_raw(con))


def test_enforce_raises_on_critical_failure():
    rows = good_rows(); rows[0]["Amount"] = -1.0
    with pytest.raises(DataValidationError):
        enforce(validate_raw(make_table(rows)))
