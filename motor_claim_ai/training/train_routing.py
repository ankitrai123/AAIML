"""Claim-routing models on the SYNTHETIC claims table: LR, Random Forest, XGBoost.
These are real trained models, but trained on simulated data - results show how the
method behaves, not how a real insurer's claims would behave."""
import json, joblib, time
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from xgboost import XGBClassifier
from common import APP
import sys; sys.path.insert(0, str(APP))
import config
from models.claim_routing import FEATURES, to_matrix
import metrics

def make_models():
    return {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, n_jobs=4, random_state=0),
        "xgboost": XGBClassifier(n_estimators=350, max_depth=4, learning_rate=0.05, subsample=0.9,
                                 colsample_bytree=0.9, n_jobs=4, random_state=0, eval_metric="mlogloss"),
    }

def main():
    df = pd.read_csv(APP / "data" / "sample_claims.csv")
    y = df.correct_track.map({t: i for i, t in enumerate(config.TRACKS)}).values
    X = to_matrix(df)
    sp = np.load(APP / "artifacts" / "routing_split.npz")   # written by generate_claims.py
    tr, va, te = sp["train"], sp["val"], sp["test"]
    models = make_models()
    out = {}
    for name, m in models.items():
        t = time.time(); m.fit(X[tr], y[tr]); fit = time.time() - t
        p = m.predict_proba(X[te])
        s = metrics.summary(p, y[te])
        s["per_class"] = {config.TRACKS[i]: v for i, v in enumerate(s["per_class"].values())}
        pi = permutation_importance(m, X[va], y[va], n_repeats=5, random_state=0, scoring="f1_macro")
        s["permutation_importance"] = sorted(
            [dict(feature=f, mean=float(a), std=float(b)) for f, a, b in
             zip(FEATURES, pi.importances_mean, pi.importances_std)], key=lambda d: -d["mean"])
        s["fit_seconds"] = fit
        t = time.time(); m.predict_proba(X[te][:1]); s["inference_ms"] = (time.time() - t) * 1000
        s["total_loss_recall"] = s["per_class"]["total_loss"]["recall"]
        pred = p.argmax(1)
        s["dangerous_error_rate"] = float(((pred == 0) & (y[te] != 0)).mean())
        if name == "xgboost":    # portable native format; XGBoost pickles break across machines
            m.save_model(APP / "artifacts" / f"routing_{name}.json")
        else:
            joblib.dump(m, APP / "artifacts" / f"routing_{name}.pkl", compress=3)
        out[name] = s
        print(name, round(s["accuracy"], 3), round(s["f1_macro"], 3), "TL recall", round(s["total_loss_recall"], 3))
    json.dump(out, open(APP / "artifacts" / "metrics_routing.json", "w"), indent=2)

if __name__ == "__main__":
    main()
