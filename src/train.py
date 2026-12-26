"""MODELLING: feature-set ablation, model comparison, cost-based threshold, rules, explainability, artefacts.
Time-based split. Choices (feature set, hyper-parameters, threshold) are made on VALIDATION only;
the test set is scored once for reporting."""
import json, warnings
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap, xgboost as xgb
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from src.config import SEED, REVIEW_COST, REPORTS, MODELS, DATA_DIR
from src import features as F

warnings.filterwarnings("ignore")


def cost(y, flag, amount):
    y, flag, amount = np.asarray(y), np.asarray(flag).astype(bool), np.asarray(amount)
    return float(amount[(y == 1) & ~flag].sum() + REVIEW_COST * flag.sum())


def prf(y, flag):
    y, flag = np.asarray(y), np.asarray(flag).astype(bool)
    tp = int(((y == 1) & flag).sum()); fp = int(((y == 0) & flag).sum()); fn = int(((y == 1) & ~flag).sum())
    return dict(alerts=int(flag.sum()), tp=tp, fp=fp, fn=fn, precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1))


def best_threshold(y, score, amount):
    cands = np.unique(np.quantile(score, np.linspace(0.90, 0.9999, 400)))
    return float(cands[int(np.argmin([cost(y, score >= t, amount) for t in cands]))])


def bootstrap_ap(y, s, n=300, seed=SEED):
    rng = np.random.RandomState(seed); y = np.asarray(y); s = np.asarray(s); vals = []
    for _ in range(n):
        i = rng.randint(0, len(y), len(y))
        if y[i].sum() > 0: vals.append(average_precision_score(y[i], s[i]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def make_xgb(c, seed=SEED):
    return xgb.XGBClassifier(n_estimators=c["n_estimators"], max_depth=c["max_depth"], learning_rate=c["learning_rate"],
                             min_child_weight=c["min_child_weight"], scale_pos_weight=c["spw"], subsample=0.8, colsample_bytree=0.8,
                             reg_lambda=5.0, random_state=seed, n_jobs=2, tree_method="hist")


def run():
    df = F.load_features(); tr, va, te = F.split(df)
    spec = F.fit_signal(tr)
    tr, va, te = (F.apply_signal(x, spec) for x in (tr, va, te))
    ytr, yva, yte = tr.Class, va.Class, te.Class
    spw = float((ytr == 0).sum() / (ytr == 1).sum())
    R = {"split": {"train": [len(tr), int(ytr.sum())], "val": [len(va), int(yva.sum())], "test": [len(te), int(yte.sum())]},
         "review_cost": REVIEW_COST, "signal_features": spec["features"]}

    # 1) ABLATION: does each group of engineered features help? (fixed config, 3 seeds, scored on val and test)
    base_cfg = dict(max_depth=4, learning_rate=0.05, n_estimators=300, min_child_weight=5, spw=spw ** 0.5)
    abl = []
    for name, cols in F.FEATURE_SETS.items():
        v_ap, t_ap = [], []
        for sd in (SEED, SEED + 1, SEED + 2):
            m = make_xgb(base_cfg, sd).fit(tr[cols], ytr)
            v_ap.append(average_precision_score(yva, m.predict_proba(va[cols])[:, 1]))
            t_ap.append(average_precision_score(yte, m.predict_proba(te[cols])[:, 1]))
        abl.append(dict(feature_set=name, n_features=len(cols), val_pr_auc=float(np.mean(v_ap)), val_sd=float(np.std(v_ap)),
                        test_pr_auc=float(np.mean(t_ap)), test_sd=float(np.std(t_ap))))
        print(f"[ablation] {name:28s} val {np.mean(v_ap):.3f}±{np.std(v_ap):.3f}  test {np.mean(t_ap):.3f}±{np.std(t_ap):.3f}")
    abl_df = pd.DataFrame(abl); abl_df.round(4).to_csv(REPORTS / "ablation.csv", index=False)
    chosen = abl_df.loc[abl_df.val_pr_auc.idxmax(), "feature_set"]            # chosen on VALIDATION only
    FEATS = F.FEATURE_SETS[chosen]; R["ablation"] = abl; R["chosen_feature_set"] = chosen
    fig, ax = plt.subplots(figsize=(8, 3.8)); x = np.arange(len(abl_df)); w = .38
    ax.bar(x - w / 2, abl_df.val_pr_auc, w, yerr=abl_df.val_sd, label="validation"); ax.bar(x + w / 2, abl_df.test_pr_auc, w, yerr=abl_df.test_sd, label="test")
    ax.set_xticks(x); ax.set_xticklabels([n.split("_")[0] for n in abl_df.feature_set]); ax.set_ylabel("PR-AUC (mean of 3 seeds)")
    ax.set_ylim(0.6, 0.95); ax.set_title("Feature-set ablation (A raw ... E all engineered); y-axis starts at 0.6"); ax.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(REPORTS / "ablation.png", dpi=130); plt.close()
    Xtr, Xva, Xte = tr[FEATS], va[FEATS], te[FEATS]

    # 2) Models
    iso = IsolationForest(n_estimators=300, random_state=SEED, n_jobs=2).fit(Xtr)
    s_iso_va, s_iso_te = -iso.decision_function(Xva), -iso.decision_function(Xte)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced")).fit(Xtr, ytr)
    s_lr_va, s_lr_te = lr.predict_proba(Xva)[:, 1], lr.predict_proba(Xte)[:, 1]
    configs = [dict(max_depth=3, learning_rate=0.05, n_estimators=300, min_child_weight=5, spw=spw ** 0.5),
               dict(max_depth=4, learning_rate=0.03, n_estimators=400, min_child_weight=5, spw=spw ** 0.5),
               dict(max_depth=5, learning_rate=0.03, n_estimators=400, min_child_weight=3, spw=1.0),
               dict(max_depth=3, learning_rate=0.05, n_estimators=300, min_child_weight=10, spw=1.0)]
    best = None; trials = []
    for i, c in enumerate(configs):
        m = make_xgb(c).fit(Xtr, ytr); ap = average_precision_score(yva, m.predict_proba(Xva)[:, 1]); trials.append(dict(config=c, val_pr_auc=ap))
        if best is None or ap > best[0]: best = (ap, m, i)
    clf = best[1]; s_x_va, s_x_te = clf.predict_proba(Xva)[:, 1], clf.predict_proba(Xte)[:, 1]
    R["isolation_forest"] = dict(pr_auc=average_precision_score(yte, s_iso_te), roc_auc=roc_auc_score(yte, s_iso_te))
    R["logistic_regression"] = dict(pr_auc=average_precision_score(yte, s_lr_te), roc_auc=roc_auc_score(yte, s_lr_te), pr_auc_ci95=bootstrap_ap(yte, s_lr_te))
    R["xgboost"] = dict(pr_auc=average_precision_score(yte, s_x_te), roc_auc=roc_auc_score(yte, s_x_te), pr_auc_ci95=bootstrap_ap(yte, s_x_te),
                        chosen_config=best[2], val_pr_auc=best[0], trials=trials)

    # 3) Threshold chosen on validation by business cost, applied once to test
    thr = best_threshold(yva, s_x_va, va.Amount); flag = s_x_te >= thr
    R["threshold"] = thr; R["xgboost"]["at_threshold"] = prf(yte, flag)
    R["cost_test"] = dict(no_model=cost(yte, np.zeros(len(te)), te.Amount), flag_everything=cost(yte, np.ones(len(te)), te.Amount),
                          isolation_forest=cost(yte, s_iso_te >= best_threshold(yva, s_iso_va, va.Amount), te.Amount),
                          logistic_regression=cost(yte, s_lr_te >= best_threshold(yva, s_lr_va, va.Amount), te.Amount),
                          xgboost=cost(yte, flag, te.Amount))

    # 4) Rules measured against the model (cut-offs picked on TRAIN only)
    cut_grid = np.quantile(tr.V14, np.linspace(0.001, 0.05, 60))
    f1 = lambda c: (lambda p: 2 * p["precision"] * p["recall"] / max(p["precision"] + p["recall"], 1e-9))(prf(ytr, tr.V14 < c))
    v14_cut = float(max(cut_grid, key=f1)); burst_cut = float(tr.txns_last_60s.quantile(0.99))
    rules = {"R1_amount_<=1": lambda d: d.Amount <= 1, "R2_amount_>10x_recent_avg": lambda d: d.amount_vs_recent_avg > 10,
             f"R3_burst_>={burst_cut:.0f}_txns_in_60s": lambda d: d.txns_last_60s >= burst_cut, f"R4_V14_<_{v14_cut:.2f}": lambda d: d.V14 < v14_cut}
    R["rules"] = {k: {"train": prf(ytr, f(tr)), "test": prf(yte, f(te))} for k, f in rules.items()}
    r4 = list(rules.values())[-1](te).values
    R["hybrid_model_or_R4"] = dict(**prf(yte, flag | r4), cost=cost(yte, flag | r4, te.Amount))
    R["hybrid_model_and_R4"] = dict(**prf(yte, flag & r4), cost=cost(yte, flag & r4, te.Amount))

    # 5) Explainability and plots
    sv = shap.TreeExplainer(clf).shap_values(Xte.sample(2000, random_state=SEED))
    plt.figure(); shap.summary_plot(sv, Xte.sample(2000, random_state=SEED), show=False, max_display=15); plt.tight_layout()
    plt.savefig(REPORTS / "shap_summary.png", dpi=130); plt.close()
    plt.figure(figsize=(6, 4.5))
    for name, s in [("Isolation Forest (unsupervised)", s_iso_te), ("Logistic Regression", s_lr_te), ("XGBoost", s_x_te)]:
        p, r, _ = precision_recall_curve(yte, s); plt.plot(r, p, label=f"{name} (AP={average_precision_score(yte, s):.2f})")
    plt.axhline(yte.mean(), ls="--", c="grey", label="Random"); plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-recall on held-out future transactions"); plt.legend(fontsize=8); plt.tight_layout()
    plt.savefig(REPORTS / "pr_curves.png", dpi=130); plt.close()

    # 6) Artefacts for the app
    MODELS.mkdir(exist_ok=True); clf.save_model(str(MODELS / "xgb_fraud.json"))
    json.dump(dict(features=FEATS, threshold=thr, v14_cut=v14_cut, burst_cut=burst_cut), open(MODELS / "meta.json", "w"), indent=1)
    out = te.copy(); out["score"] = s_x_te
    demo = pd.concat([out[out.Class == 1], out[out.Class == 0].sample(400, random_state=SEED)]).sort_values("Time")
    demo.to_csv(DATA_DIR / "demo_transactions.csv", index=False)
    json.dump(R, open(REPORTS / "metrics.json", "w"), indent=1, default=float)
    return R


if __name__ == "__main__":
    run()
