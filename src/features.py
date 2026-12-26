"""FEATURE ENGINEERING: run the SQL features, add the train-only composite signal, and analyse features."""
import json
import duckdb, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import ks_2samp
from sklearn.feature_selection import mutual_info_classif
from src.config import DB_PATH, V_COLS, TRAIN_FRAC, VAL_FRAC, REPORTS, MODELS, SEED, sql

AMOUNT_TIME = ["log_amount", "is_zero_amount", "is_micro_amount", "is_round_amount", "amount_cents", "hour_of_day"]
VELOCITY = ["secs_since_prev", "gap_avg_last10", "txns_last_60s", "txns_last_600s", "txns_last_3600s",
            "amount_sum_last_600s", "amount_max_last_600s", "amount_vs_recent_avg", "amount_z_recent"]
V_AGG = ["v_l2_norm", "n_extreme_v", "v_abs_max"]
SIGNAL = ["signal_score"]
RAW = V_COLS + ["Amount"]
FEATURE_SETS = {                      # cumulative, used by the ablation in train.py
    "A_raw (V1-V28 + Amount)": RAW,
    "B_+amount/time": RAW + AMOUNT_TIME,
    "C_+velocity": RAW + AMOUNT_TIME + VELOCITY,
    "D_+V aggregates": RAW + AMOUNT_TIME + VELOCITY + V_AGG,
    "E_+composite signal": RAW + AMOUNT_TIME + VELOCITY + V_AGG + SIGNAL,
}
SIGNAL_K = 6


def build_sql_features():
    con = duckdb.connect(str(DB_PATH))
    con.execute(sql("02_features.sql"))
    n, c = con.execute("SELECT count(*), count(*) FILTER (WHERE secs_since_prev IS NULL) FROM features").fetchone()
    con.close()
    print(f"[features] features table built: {n:,} rows")


def load_features():
    con = duckdb.connect(str(DB_PATH), read_only=True)
    df = con.execute("SELECT * FROM features ORDER BY txn_id").df()
    con.close()
    return df


def split(df):
    n = len(df); a, b = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))
    return df.iloc[:a].copy(), df.iloc[a:b].copy(), df.iloc[b:].copy()


def fit_signal(train: pd.DataFrame, k=SIGNAL_K):
    """Composite signal fitted on TRAIN only: sum of signed z-scores of the k V-features with the largest KS distance."""
    ks = {c: ks_2samp(train.loc[train.Class == 1, c], train.loc[train.Class == 0, c]).statistic for c in V_COLS}
    top = sorted(ks, key=ks.get, reverse=True)[:k]
    spec = {"features": top, "mean": {c: float(train[c].mean()) for c in top}, "std": {c: float(train[c].std()) for c in top},
            "sign": {c: float(np.sign(train.loc[train.Class == 1, c].mean() - train.loc[train.Class == 0, c].mean())) for c in top}}
    return spec


def apply_signal(df: pd.DataFrame, spec):
    z = sum(spec["sign"][c] * (df[c] - spec["mean"][c]) / spec["std"][c] for c in spec["features"])
    df["signal_score"] = z / len(spec["features"])
    return df


def analyse_features(train: pd.DataFrame, cols):
    """Univariate separation on TRAIN only (KS and mutual information) plus redundancy check."""
    rng = np.random.RandomState(SEED)
    idx = np.r_[np.where(train.Class == 1)[0], rng.choice(np.where(train.Class == 0)[0], 30000, replace=False)]
    mi = mutual_info_classif(train.iloc[idx][cols], train.iloc[idx].Class, random_state=SEED)
    rows = [(c, ks_2samp(train.loc[train.Class == 1, c], train.loc[train.Class == 0, c]).statistic, m) for c, m in zip(cols, mi)]
    out = pd.DataFrame(rows, columns=["feature", "ks", "mutual_info"]).sort_values("ks", ascending=False)
    corr = train[cols].corr().abs(); pairs = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if corr.loc[a, b] > 0.9: pairs.append((a, b, round(float(corr.loc[a, b]), 3)))
    REPORTS.mkdir(exist_ok=True)
    out.round(4).to_csv(REPORTS / "feature_analysis.csv", index=False)
    top = out.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 6)); ax.barh(top.feature, top.ks, color="#4c72b0")
    ax.set_xlabel("KS distance, fraud vs normal (train)"); ax.set_title("Top 20 features by univariate separation")
    plt.tight_layout(); plt.savefig(REPORTS / "feature_ranking.png", dpi=130); plt.close()
    return out, pairs


def run():
    build_sql_features()
    df = load_features(); tr, _, _ = split(df)
    spec = fit_signal(tr); MODELS.mkdir(exist_ok=True)
    json.dump(spec, open(MODELS / "signal_spec.json", "w"), indent=1)
    tr = apply_signal(tr, spec)
    all_cols = FEATURE_SETS["E_+composite signal"]
    out, pairs = analyse_features(tr, all_cols)
    print("[features] composite signal built from", spec["features"])
    print("[features] top 8 by KS:", list(zip(out.feature[:8], out.ks[:8].round(2))))
    print("[features] highly redundant pairs (|r|>0.9):", pairs)
    return out, pairs


if __name__ == "__main__":
    run()
