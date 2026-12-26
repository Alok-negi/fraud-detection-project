"""Central configuration: paths, constants, column lists."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_CSV = DATA_DIR / "creditcard_raw.csv"
DB_PATH = DATA_DIR / "fraud.duckdb"
SQL_DIR = ROOT / "sql"
REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

SEED = 42
TRAIN_FRAC, VAL_FRAC = 0.70, 0.15        # remaining 15% = test (time-ordered, no shuffling)
REVIEW_COST = 10.0                        # assumed cost of manually reviewing one alert

V_COLS = [f"V{i}" for i in range(1, 29)]
EXPECTED_COLUMNS = ["Time"] + V_COLS + ["Amount", "Class"]
META_COLUMNS = ["file_row", "ingested_at", "source_file"]   # added by the extract step


def sql(name: str) -> str:
    """Read a SQL file and fill in the {VCOLS} placeholder."""
    text = (SQL_DIR / name).read_text()
    subs = {
        "{VCOLS}": ", ".join(V_COLS),
        "{V_SUM_SQUARES}": " + ".join(f"{c} * {c}" for c in V_COLS),
        "{V_N_EXTREME}": " + ".join(f"CASE WHEN abs({c}) > 3 THEN 1 ELSE 0 END" for c in V_COLS),
        "{V_ABS_MAX}": "greatest(" + ", ".join(f"abs({c})" for c in V_COLS) + ")",
    }
    for k, v in subs.items():
        text = text.replace(k, v)
    return text
