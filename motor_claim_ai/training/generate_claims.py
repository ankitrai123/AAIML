"""Generate a SYNTHETIC claims table (clearly labelled) for the claim-routing models.

No public dataset links photos to claim outcomes (paper gap 1), so we simulate claims
whose correct track is set exactly as in paper section 6.1:
  total-loss review  -> final cost >= TOTAL_LOSS_RATIO x vehicle value
  fast-track         -> final cost < FAST_TRACK_LIMIT, no supplement, no structural/sensor repair
  assessor visit     -> everything else

Train/serve parity: the features the routing model sees are built exactly as the live
pipeline builds them. Every claim gets 2-4 REAL photos of its true severity, the image
model's real calibrated predictions on those photos are combined with the deployed
aggregation rule, and repair cost / hidden-damage risk come from the same rules
(business/decision_engine.py). Routing-train/val claims use training-split photos with OUT-OF-FOLD image-model
predictions (training/image_probs.py); routing-test claims (the offline replay) use
test-split photos only.
"""
import sys
import numpy as np, pandas as pd
from common import APP, load_splits, y_of
sys.path.insert(0, str(APP))
import config
from business import decision_engine

CATS = ["scratch", "dent", "lamp_glass", "bumper", "panel_crush"]
AGGREGATION = "worst"          # deployed default, paper section 5.2 step 1

def latent(n, r):
    sev = r.choice(3, n, p=[0.45, 0.35, 0.20])
    cat_p = {0: [.45, .30, .15, .10, .0], 1: [.10, .35, .15, .30, .10], 2: [.02, .13, .10, .30, .45]}
    cat = np.array([r.choice(5, p=cat_p[s]) for s in sev])
    age = np.clip(r.gamma(2.2, 2.6, n), 0.2, 20).round(1)
    value = (r.lognormal(np.log(9e5), 0.45, n) * (0.86 ** age)).clip(60_000).round(-3)
    # true visible repair cost (unknown at first notice)
    visible = np.array([18_000, 85_000, 2_60_000])[sev] * r.lognormal(0, 0.45, n)
    visible *= np.array([0.6, 1.0, 0.9, 1.1, 1.5])[cat] * (0.7 + 0.3 * np.sqrt(value / 6e5))
    airbag = (r.random(n) < np.array([0.01, 0.08, 0.45])[sev]).astype(int)
    drivable = (r.random(n) > np.array([0.02, 0.20, 0.75])[sev]).astype(int)
    true_hidden = np.clip(0.08 + 0.18 * sev + 0.25 * airbag + 0.12 * (1 - drivable)
                          + 0.10 * (cat == 4) + r.normal(0, 0.07, n), 0, 1)
    quality = np.clip(r.beta(6, 1.8, n), 0, 1).round(3)
    structural = r.random(n) < true_hidden * 0.8
    supplement = r.random(n) < (0.05 + 0.55 * true_hidden + 0.15 * (quality < 0.5))
    final = visible * (1 + supplement * r.uniform(0.2, 0.9, n) + structural * r.uniform(0.3, 1.2, n))
    tl = final >= config.TOTAL_LOSS_RATIO * value
    ft = (final < config.FAST_TRACK_LIMIT_INR) & ~supplement & ~structural
    track = np.where(tl, "total_loss", np.where(ft, "fast_track", "assessor"))
    return pd.DataFrame(dict(
        claim_id=[f"CLM-{2026_0000 + i}" for i in range(n)], true_severity=[config.SEVERITY_LABELS[s] for s in sev],
        damage_category=[CATS[c] for c in cat], vehicle_age=age, vehicle_market_value=value,
        airbag_deployed=airbag, vehicle_drivable=drivable, image_quality=quality,
        num_photos=r.integers(2, 5, n), prior_claims=r.poisson(0.35, n),
        region=r.choice(["North", "South", "East", "West"], n),
        true_visible_cost=visible.round(-2), final_cost=final.round(-2), supplement=supplement.astype(int),
        structural_repair=structural.astype(int), correct_track=track))

def image_features(df, probs, aggregation=AGGREGATION, photo_ids=None):
    """Pipeline step 4 + rules, from per-photo probabilities (None -> true severity, the oracle)."""
    out = []
    for i, r in enumerate(df.itertuples()):
        if probs is None:
            s = float(config.SEVERITY_LABELS.index(r.true_severity)); conflict = False
        else:
            plist = [{c: float(probs[j, k]) for k, c in enumerate(config.SEVERITY_LABELS)} for j in photo_ids[i]]
            agg, conflict, _ = decision_engine.aggregate(plist, aggregation)
            s = agg["moderate"] + 2 * agg["severe"]
        out.append(dict(damage_severity_score=round(s, 4), photo_conflict=int(conflict),
                        estimated_repair_cost=decision_engine.estimate_repair_cost(s, r.vehicle_market_value, r.damage_category),
                        hidden_damage_risk=round(decision_engine.hidden_damage_risk(s, r.airbag_deployed, r.vehicle_drivable,
                                                                                    r.damage_category), 4)))
    f = pd.DataFrame(out, index=df.index)
    f["repair_to_value_ratio"] = (f.estimated_repair_cost / df.vehicle_market_value).round(4)
    return f

def assign_photos(df, split_idx, r):
    """photo ids (indices into the val or test split) of matching true severity"""
    sp = load_splits(); ids = [None] * len(df)
    for split, idx in split_idx.items():
        y = np.array(y_of(sp[split]))
        pools = {c: np.where(y == k)[0] for k, c in enumerate(config.SEVERITY_LABELS)}
        for i in idx:
            row = df.iloc[i]
            ids[i] = r.choice(pools[row.true_severity], min(int(row.num_photos), len(pools[row.true_severity])), replace=False)
    return ids

def main(n=10_000, seed=7):
    r = np.random.default_rng(seed)
    df = latent(n, r)
    idx = r.permutation(n); te = np.sort(idx[: n // 4]); rest = idx[n // 4:]
    va = np.sort(rest[: len(rest) // 5]); tr = np.sort(rest[len(rest) // 5:])
    np.savez(APP / "artifacts" / "routing_split.npz", train=tr, val=va, test=te)
    photo_ids = assign_photos(df, {"train": np.concatenate([tr, va]), "test": te}, r)
    df["photo_ids"] = [";".join(map(str, p)) for p in photo_ids]
    df["photo_split"] = np.where(np.isin(np.arange(n), te), "test", "train")
    probs = {s: np.load(APP / "artifacts" / f"probs_{s}_deployed_cnn.npy") for s in ("train", "test")}
    # routing-train/val claims read (out-of-fold) train photos, routing-test claims read test photos
    feats = []
    for s, rows in (("train", np.concatenate([tr, va])), ("test", te)):
        sub = df.iloc[rows]
        feats.append(image_features(sub, probs[s], photo_ids=[photo_ids[i] for i in rows]))
    df = df.join(pd.concat(feats))
    cols = ["claim_id", "damage_severity_score", "damage_category", "estimated_repair_cost", "vehicle_age",
            "vehicle_market_value", "repair_to_value_ratio", "hidden_damage_risk", "airbag_deployed", "vehicle_drivable",
            "image_quality", "num_photos", "prior_claims", "region", "photo_conflict", "true_severity",
            "true_visible_cost", "final_cost", "supplement", "structural_repair", "correct_track", "photo_split", "photo_ids"]
    df[cols].to_csv(APP / "data" / "sample_claims.csv", index=False)
    print(df.correct_track.value_counts(normalize=True).round(3).to_dict())
    print(df.groupby("true_severity").damage_severity_score.describe()[["mean", "std"]].round(2))

if __name__ == "__main__":
    main()
