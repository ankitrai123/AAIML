"""Paper section 6.5 offline replay.

Every routing-test claim (synthetic) carries 2-4 REAL held-out test photos of its true
severity. Each scenario builds claim features exactly as the live pipeline would from
its own image model, then routes with a routing model trained the same way on
out-of-fold training photos ("run the baseline through exactly the same routing and evaluation
steps", paper gap 8):
  current practice  - every claim gets a survey (assessor)
  baseline          - colour/edge logistic regression -> features -> XGBoost routing -> rule
  cnn               - deployed CNN -> features -> XGBoost routing -> rule   (no deferral)
  cnn_deferral      - as cnn + confidence threshold and escalation rules
  oracle_severity   - true severity (upper bound for any image model)
Leakage uses the illustrative cost table C(t,k); cycle time the assumed days per track.
"""
import json, sys, time
import numpy as np, pandas as pd
from common import APP, ROOT, load_splits
sys.path.insert(0, str(APP))
import config
from models import claim_routing, model_loader
from models.claim_routing import to_matrix
from business import decision_engine
from generate_claims import image_features
from train_routing import make_models
import metrics as M

rng = np.random.default_rng(11)
TR = config.TRACKS

def decide_all(F, P, threshold):
    routes, human = [], []
    for i in range(len(F)):
        p = {t: float(P[i, k]) for k, t in enumerate(TR)}
        d = decision_engine.decide(p, F.iloc[i].to_dict(), threshold=threshold,
                                   conflict=bool(F.iloc[i].get("photo_conflict", 0)))
        routes.append(TR.index(d["route"])); human.append(d["human_review"])
    return np.array(routes), np.array(human)

def outcomes(pred, y):
    C = np.array([[config.COST_TABLE[t][k] for k in TR] for t in TR])
    leak = C[pred, y]
    cyc = np.array([config.CYCLE_DAYS[TR[p]] for p in pred]) + config.MISROUTE_EXTRA_DAYS * (pred != y)
    hand = np.array([config.HANDLING_COST[TR[p]] for p in pred])
    return leak, cyc, hand

def summary(pred, y, paid, human=None):
    from sklearn.metrics import confusion_matrix
    leak, cyc, hand = outcomes(pred, y)
    return dict(routing_accuracy=float((pred == y).mean()),
                confusion=confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
                total_loss_recall=float((pred[y == 2] == 2).mean()),
                dangerous_error_rate=float(((pred == 0) & (y != 0)).mean()),
                fast_track_share=float((pred == 0).mean()),
                fast_track_precision=float((y[pred == 0] == 0).mean()) if (pred == 0).any() else None,
                leakage_total=float(leak.sum()), leakage_per_claim=float(leak.mean()),
                leakage_rate=float(leak.sum() / paid.sum()), cycle_days_mean=float(cyc.mean()),
                handling_per_claim=float(hand.mean()),
                automated_share=float(1 - human.mean()) if human is not None else 0.0)

def bootstrap_diff(a, b, n=1000):
    idx = rng.integers(0, len(a), (n, len(a)))
    d = a[idx].mean(1) - b[idx].mean(1)
    return dict(mean=float((a - b).mean()), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])

def mcnemar(c1, c2):
    from scipy.stats import chi2
    b = int((c1 & ~c2).sum()); c = int((~c1 & c2).sum())
    stat = (abs(b - c) - 1) ** 2 / (b + c) if b + c else 0.0
    return dict(b=b, c=c, statistic=float(stat), p_value=float(chi2.sf(stat, 1)))

def main():
    df = pd.read_csv(APP / "data" / "sample_claims.csv")
    sp = np.load(APP / "artifacts" / "routing_split.npz"); tr, te = sp["train"], sp["test"]
    y_all = df.correct_track.map({t: i for i, t in enumerate(TR)}).values
    y, paid = y_all[te], df.final_cost.values[te]
    ids = [np.array(list(map(int, s.split(";")))) for s in df.photo_ids]
    probs = {k: {s: np.load(APP / "artifacts" / f"probs_{s}_{k}.npy") for s in ("train", "test")}
             for k in ("deployed_cnn", "baseline")}

    def feats(kind, agg="worst"):
        """claim features for every claim as the pipeline would compute them with this image model"""
        base = df.drop(columns=["damage_severity_score", "estimated_repair_cost", "hidden_damage_risk",
                                "repair_to_value_ratio", "photo_conflict"])
        if kind == "oracle":
            return base.join(image_features(base, None))
        parts = []
        for split in ("train", "test"):
            m = (df.photo_split == split).values
            sub = base[m]
            parts.append(image_features(sub, probs[kind][split], agg, [ids[i] for i in np.where(m)[0]]))
        return base.join(pd.concat(parts))

    def fit(F):
        m = make_models()["xgboost"]; m.fit(to_matrix(F.iloc[tr]), y_all[tr]); return m

    cnn_name = model_loader.deployed_cnn_name()
    res = dict(n_claims=int(len(te)), image_model=cnn_name, routing_model=config.DEPLOYED_ROUTING_MODEL,
               cost_table=config.COST_TABLE, cycle_days=config.CYCLE_DAYS,
               threshold=config.DEFAULT_CONFIDENCE_THRESHOLD, scenarios={})
    cur = np.ones(len(te), int)
    res["scenarios"]["current_practice"] = summary(cur, y, paid, np.ones(len(te), bool))
    stored = {}
    F_cnn = df.copy()                        # features in the CSV were built with the deployed CNN
    deployed_router = claim_routing.load()   # trained by train_routing.py on exactly these features
    plan = [("baseline", feats("baseline"), None, 0.0), ("cnn", F_cnn, deployed_router, 0.0),
            ("cnn_deferral", F_cnn, deployed_router, config.DEFAULT_CONFIDENCE_THRESHOLD),
            ("oracle_severity", feats("oracle"), None, 0.0)]
    for name, F, router, thr in plan:
        router = router or fit(F)
        Ft = F.iloc[te].reset_index(drop=True)
        P = router.predict_proba(to_matrix(Ft))
        pred, human = decide_all(Ft, P, thr)
        res["scenarios"][name] = summary(pred, y, paid, human)
        stored[name] = (pred, P, human)
        s = res["scenarios"][name]
        print(f"{name:17s} acc {s['routing_accuracy']:.3f} ft {s['fast_track_share']:.3f} ft-prec {s['fast_track_precision'] or 0:.3f} "
              f"TLrec {s['total_loss_recall']:.3f} danger {s['dangerous_error_rate']:.3f} auto {s['automated_share']:.3f} "
              f"leak {s['leakage_per_claim']:.0f} cyc {s['cycle_days_mean']:.1f}")
    # photo aggregation rules (paper gap 5): retrain routing for each rule, no deferral
    res["aggregation"] = {}
    for agg in ("worst", "mean", "weighted"):
        F = feats("deployed_cnn", agg); router = fit(F); Ft = F.iloc[te].reset_index(drop=True)
        pred, _ = decide_all(Ft, router.predict_proba(to_matrix(Ft)), 0.0)
        res["aggregation"][agg] = summary(pred, y, paid)["routing_accuracy"]
    lk = {k: outcomes(v[0], y)[0] for k, v in stored.items()}
    lk["current_practice"] = outcomes(cur, y)[0]
    res["stats"] = dict(
        leakage_cnn_minus_baseline=bootstrap_diff(lk["cnn"], lk["baseline"]),
        leakage_cnn_minus_current=bootstrap_diff(lk["cnn_deferral"], lk["current_practice"]),
        leakage_deferral_minus_cnn=bootstrap_diff(lk["cnn_deferral"], lk["cnn"]),
        cycle_deferral_minus_current=bootstrap_diff(outcomes(stored["cnn_deferral"][0], y)[1], outcomes(cur, y)[1]),
        mcnemar_cnn_vs_baseline=mcnemar(stored["cnn"][0] == y, stored["baseline"][0] == y))
    # threshold sweep (confidence slider): below threshold -> assessor
    P = stored["cnn"][1]; base_pred = stored["cnn"][0]; conf = P.max(1); sweep = []
    for t in np.round(np.arange(0.34, 1.0, 0.02), 2):
        auto = conf >= t
        pred = np.where(auto, base_pred, 1)
        sweep.append(dict(threshold=float(t), automated=float(auto.mean()), manual=float(1 - auto.mean()),
                          auto_accuracy=float((base_pred[auto] == y[auto]).mean()) if auto.any() else None,
                          errors_per_1000=float(((base_pred != y) & auto).mean() * 1000),
                          dangerous_per_1000=float(((base_pred == 0) & (y != 0) & auto).mean() * 1000),
                          leakage_per_claim=float(outcomes(pred, y)[0].mean())))
    res["threshold_sweep"] = sweep
    res["routing_calibration"] = dict(ece=M.ece(P, y), reliability=M.reliability(P, y))
    # fairness (CNN + deferral)
    dte = df.iloc[te].reset_index(drop=True); pred, _, human = stored["cnn_deferral"]
    groups = dict(vehicle_age=pd.cut(dte.vehicle_age, [0, 3, 7, 12, 30], labels=["0-3y", "3-7y", "7-12y", "12y+"]),
                  value_band=pd.cut(dte.vehicle_market_value, [0, 3e5, 6e5, 1e6, 1e9], labels=["<₹3L", "₹3-6L", "₹6-10L", ">₹10L"]),
                  region=pd.Categorical(dte.region),
                  photo_quality=pd.cut(dte.image_quality, [0, .5, .75, 1.01], labels=["low", "medium", "high"]))
    fair = {}
    for g, col in groups.items():
        fair[g] = []
        col = pd.Series(col).astype("category")
        for lvl in col.cat.categories:
            m = np.asarray(col == lvl)
            if m.sum() < 20: continue
            fair[g].append(dict(group=str(lvl), n=int(m.sum()), accuracy=float((pred[m] == y[m]).mean()),
                                fast_track_share=float((pred[m] == 0).mean()),
                                dangerous_rate=float(((pred[m] == 0) & (y[m] != 0)).mean()),
                                human_review=float(human[m].mean())))
    res["fairness"] = fair
    res["class_mix"] = {t: float((y == i).mean()) for i, t in enumerate(TR)}
    # end-to-end latency (p95) through the real app pipeline incl. quality check + Grad-CAM
    import pipeline
    test_rows = load_splits()["test"]; lat = []
    for i in te[:40]:
        files = [(f"p{j}.jpg", open(ROOT / test_rows[j]["path"], "rb").read()) for j in ids[i][:3]]
        t = time.time(); pipeline.assess(files, {}, save_uploads=False); lat.append(time.time() - t)
    res["latency_seconds"] = dict(mean=float(np.mean(lat)), p50=float(np.percentile(lat, 50)),
                                  p95=float(np.percentile(lat, 95)), max=float(np.max(lat)), n_claims=len(lat),
                                  photos_per_claim="2-3")
    (APP / "data" / "audit_log.jsonl").unlink(missing_ok=True)   # keep evaluation runs out of the audit log
    json.dump(res, open(APP / "artifacts" / "metrics_pipeline.json", "w"), indent=2)
    print(json.dumps(res["stats"], indent=1), res["latency_seconds"], res["aggregation"])

if __name__ == "__main__":
    main()
