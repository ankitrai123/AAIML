"""What-if / counterfactual analysis on the trained claim-routing model.

The routing decision is the real model + expected-cost rule; only the claim inputs are
hypothetical. Also searches for the smallest single-feature change that flips the route."""
import numpy as np
import config
from business import decision_engine
from models import claim_routing

SEARCH = {
    "estimated_repair_cost": np.geomspace(2_000, 30_00_000, 60),
    "vehicle_market_value": np.geomspace(60_000, 40_00_000, 60),
    "damage_severity_score": np.linspace(0, 2, 41),
    "hidden_damage_risk": np.linspace(0, 1, 41),
    "vehicle_age": np.linspace(0, 20, 41),
    "image_quality": np.linspace(0, 1, 41),
    "airbag_deployed": [0, 1], "vehicle_drivable": [0, 1],
}

def route(claim, model_name=None, threshold=None):
    claim = claim_routing.complete(claim)
    p = claim_routing.predict_proba(claim, model_name)
    return decision_engine.decide(p, claim, threshold=threshold)

def compare(original: dict, modified: dict, model_name=None):
    original, modified = claim_routing.complete(original), claim_routing.complete(modified)
    a, b = route(original, model_name), route(modified, model_name)
    changed = [dict(feature=k, label=claim_routing.LABELS.get(k, k), before=original.get(k), after=modified.get(k))
               for k in modified if modified.get(k) != original.get(k)]
    delta = {t: b["probabilities"][t] - a["probabilities"][t] for t in config.TRACKS}
    return dict(original=a, modified=b, changed=changed, delta=delta,
                flipped=a["route"] != b["route"], mode="model-based (trained routing model)")

def nearest_flips(claim: dict, model_name=None):
    claim = claim_routing.complete(claim)
    base = route(claim, model_name)["route"]; out = []
    for f, grid in SEARCH.items():
        cur = float(claim.get(f, 0)); best = None
        for v in grid:
            c = dict(claim, **{f: float(v)})
            r = route(c, model_name)["route"]
            if r != base:
                dist = abs(v - cur) / (max(grid) - min(grid))
                if best is None or dist < best[0]:
                    best = (dist, float(v), r)
        if best:
            out.append(dict(feature=f, label=claim_routing.LABELS[f], current=cur, flip_value=best[1],
                            new_route=best[2], relative_change=best[0]))
    return dict(current_route=base, flips=sorted(out, key=lambda d: d["relative_change"])[:6])
