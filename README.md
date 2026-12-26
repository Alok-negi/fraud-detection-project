# Transaction Fraud Detection: an end-to-end analytics pipeline

ETL, data validation, EDA, feature engineering, anomaly detection, supervised models, cost-based alerting and a scoring demo,
built on 285K public card transactions. Every number below is produced by the code in this repo (`python run_pipeline.py`).

**This is a personal learning project on a public dataset. It is not production code and not work experience.**

## Pipeline
```
creditcard.csv --extract--> raw_transactions --validate--> clean --> stg_transactions + quarantine_duplicates
   --validate (reconciliation)--> SQL features --> train-only composite signal --> ablation --> models --> threshold by cost --> app
```
All layers live in one DuckDB file (`data/fraud.duckdb`): `raw_transactions`, `stg_transactions`, `quarantine_duplicates`, `features`.

## Repository layout
| Path | What it does |
|---|---|
| `src/etl_extract.py` | Loads the CSV into `raw_transactions` untouched, with lineage columns |
| `src/validate.py` | 20 explicit checks (schema, nulls, label values, ranges, ordering, duplicates, reconciliation); CRITICAL failures stop the run |
| `sql/01_staging.sql`, `src/etl_clean.py` | Cleaning: duplicates to quarantine, types enforced, deterministic ids |
| `notebooks/01_eda.ipynb` | Exploratory analysis with executed outputs; ends with a table of findings and the decision each one caused |
| `sql/02_features.sql`, `src/features.py` | Causal SQL window features, train-only composite signal, feature analysis |
| `src/train.py` | Ablation, Isolation Forest, Logistic Regression, XGBoost, cost threshold, rules, SHAP |
| `app/app.py` | Streamlit scoring demo |
| `tests/` | 11 tests: validation catches bad data; feature SQL is causal and correct on a hand-checked example |
| `reports/`, `docs/data_dictionary.md` | Generated reports and column definitions |

## 1. Data, ETL and validation
Source: ULB / Worldline card transactions, 2 days, European cardholders (284,807 rows, 492 frauds). `V1-V28` are anonymised PCA components;
the raw columns are `Time`, `Amount` and `Class`. Download the CSV from Kaggle ("Credit Card Fraud Detection") to `data/creditcard_raw.csv`.

**Validation** runs on the raw table and again on the cleaned table ([full report](reports/data_quality_report.md)). Critical checks: exact schema,
numeric types, no nulls, `Class` in {0,1}, `Amount >= 0`, `Time` non-negative and sorted, all values finite; after cleaning: row and fraud-count
reconciliation, no duplicates left, unique contiguous ids. `tests/test_validation.py` proves each check fails when fed bad data.

**Cleaning decisions**
- **1,081 exact duplicate rows** (19 of them fraud; identical in all 31 columns incl. `Time`) go to `quarantine_duplicates`, not into the bin. Raw 284,807 = clean 283,726 + quarantined 1,081, and frauds 492 = 473 + 19 (checked in code).
- **1,808 zero-amount rows are kept** and flagged (1.4% of them are fraud, 8x the base rate).
- **Outliers are kept.** EDA showed 5% of rows are IQR outliers on V14 and they hold 87% of all frauds; clipping would delete the signal.

## 2. EDA ([notebook](notebooks/01_eda.ipynb))
Nine findings, each mapped to a pipeline decision. Highlights:
- Fraud rate is **0.17%**; accuracy is meaningless, so PR-AUC and a cost view are used.
- Fraud skews small: median amount 9.8 vs 22.0 for normal; 36% of frauds are at most 1 unit vs 11% of normal transactions.
- Fraud rate is highest in quiet (relative) night hours, for example 1.45% in hour 2 against about 0.1-0.2% in busy hours.
- V features are orthogonal (max |correlation| 0.02), so no collinearity pruning; V14, V10, V12, V11, V4, V17 separate the classes best (KS 0.75-0.84).
- **Drift:** 14 of 29 features have PSI > 0.10 between train and test, and the fraud rate falls from 0.18% (train) to 0.12% (test). Hence a time-ordered split.

![class balance](reports/eda/class_balance.png) ![ks](reports/eda/ks_ranking.png) ![drift](reports/eda/drift_psi.png)

## 3. Feature engineering
Built in SQL (DuckDB window functions), all **causal** (only the current and earlier transactions; a test checks that same-second transactions do not leak):
amount features (log, zero, micro, round, cents), relative hour, velocity (gap to previous, 60 s / 10 min / 1 h counts, 10-min amount sum and max),
amount vs the previous 100 transactions (ratio and z-score), aggregates over V1-V28 (L2 norm, count of |V| > 3, max |V|), and a composite signal
(sum of signed z-scores of the six best V features, with all statistics fitted on the train split only). See [data dictionary](docs/data_dictionary.md).

**Do the engineered features help? I tested it** (XGBoost, fixed settings, mean ± sd over 3 seeds):

| Feature set | # features | Validation PR-AUC | Test PR-AUC |
|---|---|---|---|
| A_raw (V1-V28 + Amount) | 29 | 0.855 ± 0.006 | 0.762 ± 0.002 |
| B_+amount/time | 35 | 0.855 ± 0.010 | 0.761 ± 0.001 |
| C_+velocity | 44 | 0.855 ± 0.002 | 0.755 ± 0.003 |
| D_+V aggregates | 47 | 0.861 ± 0.004 | 0.764 ± 0.004 |
| E_+composite signal | 48 | 0.868 ± 0.005 | 0.762 ± 0.001 |

Result: adding all engineered features moved validation PR-AUC by +0.012 and test PR-AUC by -0.000, so they did **not** improve the held-out result.
The full set (E) was chosen because it scored best on validation, but the gain did not carry over to test, and the gaps are within noise
(the test set has 52 frauds). Gradient boosting already extracts most of the signal from the PCA features. The engineered features still serve a purpose:
they power the explainable rules and the reason codes in the app. I did not drop them because of the ablation; I am reporting what it showed.

![ablation](reports/ablation.png)

## 4. Models and results
Time-ordered split (no shuffling): train 198,608 rows (366 frauds), validation 42,559 (55), test 42,559 (52).
Feature set, hyper-parameters and threshold are chosen on validation; test is scored once. Cost = missed-fraud amount + 10 per alert (assumed review cost).

| Model | PR-AUC (test) | 95% bootstrap interval | ROC-AUC | Cost on test |
|---|---|---|---|---|
| No model | n/a | n/a | n/a | 6,169 |
| Isolation Forest (unsupervised) | 0.039 | n/a | 0.926 | 7,583 |
| Logistic Regression | 0.725 | 0.59 - 0.84 | 0.976 | 2,870 |
| XGBoost | 0.753 | 0.61 - 0.85 | 0.982 | 2,842 |

At the validation-chosen threshold (0.68) XGBoost raises **47 alerts: 39 of 52 frauds caught (recall 75%), 8 false alarms (precision 83%)**; cost is about 54% lower than doing nothing (flagging everything would cost 425,590).

![PR curves](reports/pr_curves.png) ![SHAP](reports/shap_summary.png)

**What the results say**
- ROC-AUC is high for every model and hides the problem. Isolation Forest has ROC-AUC 0.93 but PR-AUC 0.04, and its alerts cost more than doing nothing: fraud here is not "unusual overall", so labels beat unsupervised scoring.
- XGBoost and Logistic Regression are statistically indistinguishable: their intervals overlap almost completely and their costs are close (2,842 vs 2,870).
- Hand-written rules were weak. Amount <= 1, 10x spike and burst rules have precision under 1% on test (0.4%, 0.3%; the burst rule never fires on test because the burst level drifted). A rule on the top model feature (`R4_V14_<_-5.32`, cut-off picked on train) reaches 65% precision and 58% recall.
- Model OR rule gave no gain (cost 2,962); model AND rule gave precision 88% but recall 58% (cost 3,892), a precision-over-recall trade-off.

## 5. Limitations
- **Tiny evaluation sets:** 55 frauds in validation and 52 in test; the XGBoost PR-AUC interval spans 0.61-0.85. Small differences between models are not meaningful.
- **No customer, card or merchant ID,** so velocity is measured over the whole stream, not per customer, which is the core of real fraud systems.
- `V1-V28` are anonymised, so reasons cannot be translated into business language.
- `Time` is relative to the first transaction, so `hour_of_day` is not a clock hour.
- **Two days of data with clear drift;** no adversarial testing against an adaptive fraudster.
- The review cost (10) is an assumption, and the chosen threshold depends on it.
- The app's demo sample keeps all test frauds plus 400 random normal rows, so fraud looks far more common there than in reality.

## 6. Run it
```
pip install -r requirements.txt
# put the Kaggle CSV at data/creditcard_raw.csv
python run_pipeline.py --eda     # ETL, validation, features, ablation, models, reports, executes the EDA notebook
pytest                           # unit tests
streamlit run app/app.py         # scoring demo
```
Two full runs from scratch produce identical metrics (fixed seeds, deterministic ordering).

## 7. Next steps
Per-customer features (needs IDs), probability calibration, drift monitoring and retraining triggers, adversarial perturbation tests, an alert review queue ranked by expected loss.
