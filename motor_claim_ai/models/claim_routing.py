"""Claim-routing prediction model (structured claim features -> track probabilities).

Separate task from image severity classification: SHAP explanations of this model
explain *routing*, not the image model."""
import joblib
import numpy as np
import pandas as pd
import config

CATS = ["scratch", "dent", "lamp_glass", "bumper", "panel_crush"]
NUMERIC = ["damage_severity_score", "estimated_repair_cost", "vehicle_age", "vehicle_market_value",
           "repair_to_value_ratio", "hidden_damage_risk", "airbag_deployed", "vehicle_drivable",
           "image_quality", "num_photos", "prior_claims"]
FEATURES = NUMERIC + [f"category_{c}" for c in CATS]
LABELS = {
    "damage_severity_score": "Damage severity (AI score 0-2)", "estimated_repair_cost": "Estimated repair cost (₹)",
    "vehicle_age": "Vehicle age (years)", "vehicle_market_value": "Vehicle market value (₹)",
    "repair_to_value_ratio": "Repair cost / vehicle value", "hidden_damage_risk": "Hidden damage risk",
    "airbag_deployed": "Airbag deployed", "vehicle_drivable": "Vehicle drivable",
    "image_quality": "Image quality", "num_photos": "Number of photos", "prior_claims": "Prior claims",
    **{f"category_{c}": f"Category: {c.replace('_', ' ')}" for c in CATS},
}

def to_matrix(df: pd.DataFrame) -> np.ndarray:
    d = df.copy()
    d["repair_to_value_ratio"] = d["estimated_repair_cost"] / d["vehicle_market_value"].clip(lower=1)
    for c in CATS:
        d[f"category_{c}"] = (d["damage_category"] == c).astype(float)
    return d[FEATURES].astype(float).values

DEFAULTS = dict(damage_severity_score=1.0, damage_category="dent", estimated_repair_cost=60000,
                vehicle_age=5, vehicle_market_value=500000, hidden_damage_risk=0.3, airbag_deployed=0,
                vehicle_drivable=1, image_quality=0.8, num_photos=4, prior_claims=0)

def complete(claim: dict) -> dict:
    """Fill missing claim fields with documented defaults (so rules and model see the same claim)."""
    base = dict(DEFAULTS)
    base.update({k: v for k, v in (claim or {}).items() if v is not None and k in DEFAULTS})
    for k in NUMERIC:
        if k != "repair_to_value_ratio":
            base[k] = float(base[k])
    return base

def from_dict(claim: dict) -> pd.DataFrame:
    return pd.DataFrame([complete(claim)])

_cache = {}
def load(name=None):
    name = name or config.DEPLOYED_ROUTING_MODEL
    if name not in _cache:
        js = config.ARTIFACTS / f"routing_{name}.json"
        if js.exists():                     # XGBoost's own portable format (pickles are not portable across machines)
            from xgboost import XGBClassifier
            m = XGBClassifier(); m.load_model(js)
            _cache[name] = m
        else:
            _cache[name] = joblib.load(config.ARTIFACTS / f"routing_{name}.pkl")
    return _cache[name]

def predict_proba(claim: dict, name=None) -> dict:
    p = load(name).predict_proba(to_matrix(from_dict(claim)))[0]
    return {t: float(p[i]) for i, t in enumerate(config.TRACKS)}
