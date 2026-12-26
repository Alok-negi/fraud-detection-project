import json, pathlib
import numpy as np, pandas as pd, streamlit as st, xgboost as xgb

ROOT = pathlib.Path(__file__).resolve().parent.parent
meta = json.load(open(ROOT / "models" / "meta.json"))
FEATURES, DEFAULT_THR = meta["features"], meta["threshold"]
V14_CUT = meta.get("v14_cut", -5.67)

@st.cache_resource
def load_model():
    m = xgb.XGBClassifier(); m.load_model(str(ROOT / "models" / "xgb_fraud.json")); return m

@st.cache_data
def load_data():
    return pd.read_csv(ROOT / "data" / "demo_transactions.csv")

model, demo = load_model(), load_data()
st.set_page_config(page_title="Fraud detection demo", layout="wide")
st.title("Transaction fraud scoring demo")
st.caption("XGBoost trained on the public ULB credit-card dataset (anonymised PCA features V1-V28). "
           "Demo rows are held-out FUTURE transactions the model never saw in training.")

thr = st.sidebar.slider("Alert threshold (fraud probability)", 0.01, 0.99, float(round(DEFAULT_THR, 2)), 0.01,
                        help="Default = threshold that minimised cost on the validation set.")
demo["alert"] = demo["score"] >= thr
st.sidebar.metric("Alerts in demo sample", int(demo.alert.sum()))
tp = int((demo.alert & (demo.Class == 1)).sum()); fp = int((demo.alert & (demo.Class == 0)).sum())
st.sidebar.write(f"Caught {tp} of {int(demo.Class.sum())} frauds, {fp} false alarms")
st.sidebar.caption("The demo sample keeps all test frauds plus 400 random normal rows, so fraud is far more common here than in real life.")

ids = demo.txn_id.astype(int).tolist()
pick = st.selectbox("Pick a transaction", ids, index=0, format_func=lambda i: f"txn {i}  |  amount {demo.loc[demo.txn_id == i, 'Amount'].iloc[0]:.2f}")
row = demo[demo.txn_id == pick].iloc[0]
X = row[FEATURES].astype(float).to_frame().T
score = float(model.predict_proba(X)[:, 1][0])

c1, c2, c3 = st.columns(3)
c1.metric("Fraud probability", f"{score:.1%}")
c2.metric("Decision", "ALERT - review" if score >= thr else "Allow")
c3.metric("Amount", f"{row.Amount:.2f}")

contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0][:-1]
top = pd.DataFrame({"feature": FEATURES, "value": X.iloc[0].values, "pushes_score": contrib})
top = top.reindex(top.pushes_score.abs().sort_values(ascending=False).index).head(8)
st.subheader("Why this score? (top contributing features)")
st.dataframe(top.style.format({"value": "{:.3f}", "pushes_score": "{:+.3f}"}), hide_index=True, width="stretch")
st.caption("Positive = pushes towards fraud, negative = pushes towards normal (log-odds contribution).")

st.subheader("Analyst signals")
BURST = meta.get("burst_cut", 259)
sig = pd.DataFrame([
    ("Amount <= 1 (card-testing style)", bool(row.Amount <= 1)),
    ("Amount > 10x recent average", bool(row.amount_vs_recent_avg > 10)),
    (f"Burst: >= {BURST:.0f} transactions in 60 s", bool(row.txns_last_60s >= BURST)),
    (f"V14 below {V14_CUT:.2f} (strongest single signal)", bool(row.V14 < V14_CUT)),
], columns=["signal", "fires"])
st.dataframe(sig, hide_index=True, width="stretch")
st.caption("Only the V14 rule is strong on its own (about 65% precision on test); the first three have precision under 1%. See README.")

if st.checkbox("Reveal the true label"):
    st.write("Actual label:", "FRAUD" if row.Class == 1 else "normal")
