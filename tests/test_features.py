"""Feature SQL must be causal (no look-ahead) and correct on a hand-checkable example."""
import duckdb
from src.config import V_COLS, sql


def build(rows):
    con = duckdb.connect()
    v = ", ".join(f"{c} DOUBLE" for c in V_COLS)
    con.execute(f"CREATE TABLE stg_transactions (txn_id BIGINT, file_row BIGINT, Time DOUBLE, {v}, Amount DOUBLE, Class TINYINT, amount_is_zero BOOLEAN)")
    for i, (t, amt) in enumerate(rows, start=1):
        con.execute("INSERT INTO stg_transactions VALUES (" + ",".join(["?"] * (len(V_COLS) + 6)) + ")",
                    [i, i, t] + [0.0] * len(V_COLS) + [amt, 0, amt == 0])
    con.execute(sql("02_features.sql"))
    return con


ROWS = [(0, 10.0), (0, 20.0), (0, 30.0), (30, 40.0), (61, 50.0), (61, 0.0)]


def col(con, name):
    return [r[0] for r in con.execute(f"SELECT {name} FROM features ORDER BY txn_id").fetchall()]


def test_gap_to_previous_transaction():
    assert col(build(ROWS), "secs_since_prev") == [0, 0, 0, 30, 31, 0]


def test_window_counts_ignore_later_rows_in_same_second():
    # rows 1-3 share Time=0: each must only count itself and EARLIER rows, not its same-second successors
    assert col(build(ROWS), "txns_last_60s") == [1, 2, 3, 4, 2, 3]


def test_amount_vs_recent_average_uses_only_past():
    got = col(build(ROWS), "amount_vs_recent_avg")
    assert got[0] == 1                      # no history: neutral value
    assert abs(got[1] - 20 / 10) < 1e-9     # history = [10]
    assert abs(got[2] - 30 / 15) < 1e-9     # history = [10, 20]


def test_amount_flags():
    con = build(ROWS)
    assert col(con, "is_zero_amount") == [0, 0, 0, 0, 0, 1]
    assert col(con, "is_round_amount")[0] == 1
