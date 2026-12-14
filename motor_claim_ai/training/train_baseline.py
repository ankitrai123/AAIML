"""Model A: hand-crafted colour/edge/texture features + Logistic Regression / Random Forest."""
import json, time, joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.inspection import permutation_importance
from common import APP, ROOT, load_splits, y_of
from utils.features import extract_path, FEATURE_NAMES
import metrics

def feats(rows):
    return np.stack(Parallel(n_jobs=4)(delayed(extract_path)(ROOT / r["path"]) for r in rows))

def main():
    sp = load_splits()
    X = {s: feats(sp[s]) for s in sp}; Y = {s: np.array(y_of(sp[s])) for s in sp}
    np.savez_compressed(APP / "artifacts" / "baseline_features.npz",
                        **{f"X_{s}": X[s] for s in X}, **{f"y_{s}": Y[s] for s in Y})
    models = {
        "logreg": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000)),
        "random_forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=3, n_jobs=4, random_state=42),
    }
    res = {}
    for name, m in models.items():
        t = time.time(); m.fit(X["train"], Y["train"]); fit_s = time.time() - t
        out = {}
        for s in ("val", "test"):
            t = time.time(); p = m.predict_proba(X[s]); dt = (time.time() - t) / len(X[s])
            out[s] = metrics.summary(p, Y[s])
        # feature extraction dominates inference time - time it on 30 images
        t = time.time(); [extract_path(ROOT / r["path"]) for r in sp["test"][:30]]
        fe = (time.time() - t) / 30
        pi = permutation_importance(m, X["val"], Y["val"], n_repeats=8, random_state=0,
                                    scoring="f1_macro", n_jobs=4)
        order = np.argsort(-pi.importances_mean)[:15]
        out["permutation_importance"] = [dict(feature=FEATURE_NAMES[i], mean=float(pi.importances_mean[i]),
                                              std=float(pi.importances_std[i])) for i in order]
        out["fit_seconds"] = fit_s
        out["inference_ms_per_image"] = (fe + dt) * 1000
        joblib.dump(m, APP / "artifacts" / f"baseline_{name}.pkl", compress=3)
        out["model_size_mb"] = (APP / "artifacts" / f"baseline_{name}.pkl").stat().st_size / 1e6
        np.save(APP / "artifacts" / f"probs_test_baseline_{name}.npy", m.predict_proba(X["test"]))
        res[name] = out
        print(name, {s: round(out[s]["f1_macro"], 3) for s in ("val", "test")},
              "qwk", round(out["test"]["qwk"], 3))
    json.dump(res, open(APP / "artifacts" / "metrics_baseline.json", "w"), indent=2)

if __name__ == "__main__":
    main()
