"""Builds and executes notebooks/01_eda.ipynb (run from the project root: python notebooks/_build_eda_notebook.py)."""
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = []

cells.append(md("""# Exploratory data analysis: credit-card fraud

**Goal:** understand the data before modelling, and record which findings change the pipeline.

**Data:** ULB / Worldline card transactions, two days, European cardholders. `V1-V28` are anonymised PCA components,
`Time` is seconds since the first transaction, `Amount` is the transaction value, `Class` = 1 for fraud.

**Rules for this notebook**
- General overview uses the full cleaned table (`stg_transactions`, output of the ETL step).
- Every statistic that informs modelling (feature separation, thresholds) uses the **train split only** (first 70% by time),
  so nothing about the validation or test period leaks into decisions.
- The only exception is the drift section, which compares train with test on purpose."""))

cells.append(code("""import duckdb, numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import ks_2samp
from src.config import DB_PATH, V_COLS, REPORTS, TRAIN_FRAC, VAL_FRAC

sns.set_theme(style="whitegrid", context="notebook")
OUT = REPORTS / "eda"; OUT.mkdir(parents=True, exist_ok=True)
con = duckdb.connect(str(DB_PATH), read_only=True)
d = con.execute("SELECT * FROM stg_transactions ORDER BY txn_id").df()
n = len(d); a, b = int(n * TRAIN_FRAC), int(n * (TRAIN_FRAC + VAL_FRAC))
tr, va, te = d.iloc[:a], d.iloc[a:b], d.iloc[b:]
print(f"rows={n:,}  train={len(tr):,}  val={len(va):,}  test={len(te):,}")"""))

cells.append(md("## 1. Structure and quality"))
cells.append(code("""print("shape:", d.shape)
print(d.dtypes.value_counts().to_string(), "\\n")
print("memory (MB):", round(d.memory_usage(deep=True).sum() / 1e6, 1))
print("nulls:", int(d.isna().sum().sum()))
print("time span (hours):", round(d.Time.max() / 3600, 2))
d[["Time", "V1", "V2", "Amount", "Class"]].describe().T.round(3)"""))

cells.append(code("""raw = con.execute("SELECT count(*) n, sum(Class) f FROM raw_transactions").fetchone()
clean = con.execute("SELECT count(*) n, sum(Class) f FROM stg_transactions").fetchone()
quar = con.execute("SELECT count(*) n, sum(Class) f FROM quarantine_duplicates").fetchone()
print(f"raw rows          {raw[0]:>9,}  (fraud {int(raw[1])})")
print(f"quarantined dupes {quar[0]:>9,}  (fraud {int(quar[1])})")
print(f"clean rows        {clean[0]:>9,}  (fraud {int(clean[1])})")
sizes = con.execute('''SELECT copies, count(*) AS groups FROM (
          SELECT count(*) AS copies FROM raw_transactions GROUP BY Time, V1, V2, V3, V4, Amount, Class HAVING count(*) > 1)
          GROUP BY copies ORDER BY copies''').df()
sizes"""))
cells.append(md("""**Finding 1 - exact duplicates.** 1,081 rows are exact copies of an earlier row in all 31 columns, including `Time` to the second;
19 of them are fraud. Duplicates inflate the fraud count and, with a time split, can put a copy in both train and test, which flatters the metrics.
They are moved to a quarantine table (not silently deleted), leaving 283,726 rows and 473 frauds.

**Finding 2 - no nulls, no non-finite values, `Time` sorted, `Class` binary.** The validation layer checks all of this on every run."""))

cells.append(md("## 2. Target: class imbalance"))
cells.append(code("""cnt = d.Class.value_counts().sort_index()
print(cnt.to_string()); print(f"fraud rate: {d.Class.mean():.4%}")
print("fraud rate by split:", {k: round(v.Class.mean() * 100, 3) for k, v in {"train": tr, "val": va, "test": te}.items()}, "(%)")
print("frauds by split:", {k: int(v.Class.sum()) for k, v in {"train": tr, "val": va, "test": te}.items()})
fig, ax = plt.subplots(figsize=(4.5, 3.2)); sns.barplot(x=["normal", "fraud"], y=cnt.values, ax=ax); ax.set_yscale("log")
ax.set_ylabel("transactions (log scale)"); ax.set_title("Class balance"); plt.tight_layout(); plt.savefig(OUT / "class_balance.png", dpi=130); plt.show()"""))
cells.append(md("""**Finding 3 - extreme imbalance (about 1 fraud in 600).** Accuracy is meaningless here (predicting "normal" always scores 99.8%).
Evaluation must use precision-recall metrics and a cost view. The fraud rate also drifts down across the period, and the validation and test
sets hold only 55 and 52 frauds, so every metric from them is noisy; the README says so and reports bootstrap intervals."""))

cells.append(md("## 3. Amount"))
cells.append(code("""print(d.groupby("Class").Amount.describe().round(2).to_string())
print()
print(f"Amount == 0: {int((d.Amount == 0).sum()):,} rows, fraud rate {d[d.Amount == 0].Class.mean():.2%}")
print(f"Share of transactions with Amount <= 1:  normal {(d[d.Class==0].Amount<=1).mean():.1%}  fraud {(d[d.Class==1].Amount<=1).mean():.1%}")
dd = d.copy(); dd["decile"] = pd.qcut(dd.Amount.rank(method="first"), 10, labels=False) + 1
dec = dd.groupby("decile").agg(amount_from=("Amount", "min"), amount_to=("Amount", "max"), n=("Class", "size"), fraud_rate=("Class", "mean"))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for cl, name in [(0, "normal"), (1, "fraud")]:
    sns.histplot(np.log1p(d[d.Class == cl].Amount), bins=60, stat="density", element="step", fill=False, label=name, ax=ax[0])
ax[0].set_xlabel("log(1 + Amount)"); ax[0].set_title("Amount distribution by class"); ax[0].legend()
sns.barplot(x=dec.index, y=dec.fraud_rate * 100, ax=ax[1], color="#4c72b0"); ax[1].set_xlabel("Amount decile (1 = smallest)")
ax[1].set_ylabel("fraud rate (%)"); ax[1].set_title("Fraud rate by amount decile"); plt.tight_layout()
plt.savefig(OUT / "amount.png", dpi=130); plt.show(); dec.round(4)"""))
cells.append(md("""**Finding 4 - fraud skews small, with a long tail.** The median fraud is 9.8 against 22.0 for normal transactions, and 36% of frauds are
at most 1 unit against 11% of normal ones (a card-testing pattern). Fraud rate by decile is U-shaped: highest in the smallest decile (about 0.6%)
and rising again in the top decile (about 0.3%). The mean fraud (123.9) is above the normal mean (88.4) because of a few large ones.
**Action:** engineer `log_amount`, `is_micro_amount`, `is_zero_amount`, `is_round_amount` and amount relative to recent activity."""))

cells.append(md("## 4. Time"))
cells.append(code("""dd = d.copy(); dd["hour"] = (dd.Time // 3600).astype(int) % 24
h = dd.groupby("hour").agg(n=("Class", "size"), frauds=("Class", "sum"), fraud_rate=("Class", "mean"))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
sns.barplot(x=h.index, y=h.n, ax=ax[0], color="#4c72b0"); ax[0].set_title("Transactions per hour (hour = Time // 3600 mod 24)")
sns.barplot(x=h.index, y=h.fraud_rate * 100, ax=ax[1], color="#c44e52"); ax[1].set_title("Fraud rate per hour (%)"); ax[1].set_ylabel("%")
plt.tight_layout(); plt.savefig(OUT / "time.png", dpi=130); plt.show()
gap = d.Time.diff().dropna()
print("share of transactions arriving in the same second as the previous one:", round((gap == 0).mean(), 3))
print("gap quantiles (s):", gap.quantile([.5, .9, .99, 1]).to_dict())
h.round(4).T"""))
cells.append(md("""**Finding 5 - fraud concentrates in quiet hours.** Volume drops sharply in the early hours of the cycle and the fraud rate rises:
hours 2 and 4 show 1.45% and 1.04%, against 0.1-0.2% in busy daytime hours. `Time` starts at the first transaction, so these are *relative*
hours, not clock hours; the pattern is a plausible "night" effect but should be read with that caveat. With 473 frauds, single-hour rates are noisy.
**Action:** keep a relative `hour_of_day` feature, plus velocity features (56% of transactions arrive in the same second as the previous one,
so short-window counts and gaps carry information). Raw `Time` is dropped from the model (the test period lies outside the training range)."""))

cells.append(md("## 5. Which features separate fraud from normal? (train split only)"))
cells.append(code("""feats = V_COLS + ["Amount"]
rows = []
for c in feats:
    f, g = tr[tr.Class == 1][c], tr[tr.Class == 0][c]
    rows.append((c, ks_2samp(f, g).statistic, f.mean() - g.mean(), f.median(), g.median()))
sep = pd.DataFrame(rows, columns=["feature", "ks", "mean_diff", "fraud_median", "normal_median"]).sort_values("ks", ascending=False)
sep.to_csv(OUT / "feature_separation_train.csv", index=False)
fig, ax = plt.subplots(figsize=(8, 5)); sns.barplot(data=sep, y="feature", x="ks", color="#4c72b0", ax=ax)
ax.set_title("Kolmogorov-Smirnov distance between fraud and normal (train)"); plt.tight_layout()
plt.savefig(OUT / "ks_ranking.png", dpi=130); plt.show()
print("top 8:", list(zip(sep.feature[:8], sep.ks[:8].round(2))))
print("weakest 5:", list(zip(sep.feature[-5:], sep.ks[-5:].round(2))))"""))
cells.append(code("""top = list(sep.feature[:6])
fig, axes = plt.subplots(2, 3, figsize=(12, 6))
for c, ax in zip(top, axes.ravel()):
    for cl, name in [(0, "normal"), (1, "fraud")]:
        sns.histplot(tr[tr.Class == cl][c].clip(tr[c].quantile(.005), tr[c].quantile(.995)), bins=50, stat="density",
                     element="step", fill=False, label=name, ax=ax)
    ax.set_title(c); ax.legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT / "top_features.png", dpi=130); plt.show()"""))
cells.append(md("""**Finding 6 - a handful of features carry most of the signal.** V14, V10, V12, V11, V4, V17 and V16 separate the classes best
(KS 0.72-0.84); V22, V13 and V26 barely separate them (KS under 0.1). Fraud sits in the tails of these features: strongly negative V14, V10, V12, V17,
and positive V4, V11. **Action:** build a train-only composite signal from the top features, and test in an ablation whether engineered features
really help instead of assuming it."""))

cells.append(md("## 6. Correlations"))
cells.append(code("""cor = d[V_COLS + ["Amount", "Class"]].corr()
vv = cor.loc[V_COLS, V_COLS].abs().values.copy(); np.fill_diagonal(vv, 0)
print("max |correlation| between any two V features:", vv.max().round(3))
print("most correlated with Amount:", cor["Amount"].drop("Amount").abs().sort_values(ascending=False).head(4).round(2).to_dict())
print("most correlated with Class :", cor["Class"].drop("Class").abs().sort_values(ascending=False).head(5).round(2).to_dict())
fig, ax = plt.subplots(figsize=(9, 7)); sns.heatmap(cor, cmap="coolwarm", center=0, vmin=-1, vmax=1, ax=ax, cbar_kws={"shrink": .7})
ax.set_title("Correlation matrix"); plt.tight_layout(); plt.savefig(OUT / "correlation.png", dpi=130); plt.show()"""))
cells.append(md("""**Finding 7 - V features are orthogonal by construction (PCA).** The largest correlation between any two is 0.02, so there is nothing to prune for
multicollinearity, and linear models are not hurt by redundancy. The only real structure is `Amount` against V2 (0.53), V7, V5 and V20. Linear correlation
with `Class` is modest (up to 0.31) even for the best features, because the signal sits in the tails rather than in a linear trend, which is why
KS distance and tree models do better than Pearson correlation here."""))

cells.append(md("## 7. Drift between train and test"))
cells.append(code("""def psi(x, y, bins=10):
    q = np.quantile(x, np.linspace(0, 1, bins + 1)); q[0], q[-1] = -np.inf, np.inf
    px = np.clip(np.histogram(x, q)[0] / len(x), 1e-4, None); py = np.clip(np.histogram(y, q)[0] / len(y), 1e-4, None)
    return float(((py - px) * np.log(py / px)).sum())
ps = pd.Series({c: psi(tr[c], te[c]) for c in feats}).sort_values(ascending=False)
print("features with PSI > 0.10:", int((ps > .10).sum()), " > 0.25:", int((ps > .25).sum()), "(of", len(ps), ")")
fig, ax = plt.subplots(figsize=(8, 4.5)); sns.barplot(x=ps.head(12).values, y=ps.head(12).index, color="#dd8452", ax=ax)
ax.axvline(.1, ls="--", c="grey"); ax.axvline(.25, ls="--", c="red"); ax.set_title("Population stability index, train vs test (top 12)")
plt.tight_layout(); plt.savefig(OUT / "drift_psi.png", dpi=130); plt.show(); ps.head(8).round(3)"""))
cells.append(md("""**Finding 8 - substantial covariate drift.** 14 of 29 features have a PSI above 0.10 and 5 above 0.25 between the first 70% and the last 15% of the
period (V1 is the largest at about 1.0), and the fraud rate falls from 0.18% (train) to 0.12% (test). The data covers only two days, so this
may be a daily cycle, not a lasting shift, but it means a random split would overstate performance. **Action:** time-ordered split, and drift is
listed as a limitation instead of being ignored."""))

cells.append(md("## 8. Outliers"))
cells.append(code("""rows = []
for c in ["V14", "V17", "V12", "V10", "Amount"]:
    q1, q3 = d[c].quantile([.25, .75]); iqr = q3 - q1; o = (d[c] < q1 - 1.5 * iqr) | (d[c] > q3 + 1.5 * iqr)
    rows.append((c, o.mean(), d[o].Class.mean(), d[o].Class.sum() / d.Class.sum()))
pd.DataFrame(rows, columns=["feature", "share_of_rows_flagged", "fraud_rate_in_flagged", "share_of_all_frauds_flagged"]).round(3)"""))
cells.append(md("""**Finding 9 - outliers are the signal, so they are kept.** 5% of rows are IQR outliers on V14, and they contain 87% of all frauds (fraud rate 2.9%
against 0.17% overall). Clipping or removing outliers would delete the fraud. The cleaning step therefore keeps extremes (including the maximum amount of 25,691)
and relies on tree models and scaling inside the linear baseline."""))

cells.append(md("""## 9. What the EDA changed in the pipeline
| Finding | Decision |
|---|---|
| 1,081 exact duplicates | Quarantine, do not delete silently; reconcile counts after cleaning |
| 0.17% fraud, drift, tiny validation/test fraud counts | Time split, PR-AUC and cost metrics, bootstrap intervals, honest limitations |
| Small and zero amounts over-represented in fraud | Amount features: log, micro, zero, round, ratio to recent average |
| Fraud in quiet hours, bursts of same-second transactions | Relative hour and velocity features (gaps, 60 s / 600 s / 3600 s counts and sums) |
| A few V features dominate | Train-only composite signal; ablation tests whether it helps |
| V features uncorrelated | No pruning for collinearity |
| Outliers hold most of the fraud | No clipping or outlier removal |
| Raw `Time` outside training range at test time | Drop raw `Time` from the model |"""))

nb = nbf.v4.new_notebook(); nb.cells = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
ExecutePreprocessor(timeout=600, kernel_name="python3").preprocess(nb, {"metadata": {"path": "."}})
nbf.write(nb, "notebooks/01_eda.ipynb"); print("notebook written")
