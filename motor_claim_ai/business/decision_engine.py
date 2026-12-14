"""Paper section 5.2: from photos to one decision per claim.

  1. combine photos (worst-photo / mean / confidence-weighted)
  2. add first-notice facts (vehicle age, value, airbag, drivable)
  3. calibrated routing probabilities p(k|x)
  4. choose t minimising sum_k p(k|x) C(t,k)
  5. hold back when unsure + explicit human-escalation conditions
The output is an AI RECOMMENDATION; the final settlement decision stays with the insurer.
"""
import numpy as np
import config

def expected_costs(probs: dict, cost_table=None):
    C = cost_table or config.COST_TABLE
    return {t: float(sum(probs[k] * C[t][k] for k in config.TRACKS)) for t in config.TRACKS}

def decide(probs: dict, claim: dict | None = None, threshold=None, cost_table=None, quality=None,
           authenticity_flag=False, conflict=False):
    claim = claim or {}
    threshold = config.DEFAULT_CONFIDENCE_THRESHOLD if threshold is None else threshold
    ec = expected_costs(probs, cost_table)
    model_route = min(ec, key=ec.get)
    conf = max(probs.values())
    escalations = []
    if quality is not None and not quality:
        escalations.append(dict(code="image_quality", severity="amber",
                                text="One or more photos failed the quality check - retake requested."))
    if authenticity_flag:
        escalations.append(dict(code="fraud", severity="red",
                                text="Possible re-used photo - referred to the special investigations team."))
    if conf < threshold:
        escalations.append(dict(code="low_confidence", severity="amber",
                                text=f"Top routing probability {conf:.0%} is below the {threshold:.0%} threshold."))
    if claim.get("hidden_damage_risk", 0) >= 0.5 and model_route == "fast_track":
        escalations.append(dict(code="hidden_damage", severity="amber",
                                text="High hidden/structural damage risk - not eligible for fast track."))
    if claim.get("airbag_deployed") and model_route == "fast_track":
        escalations.append(dict(code="airbag", severity="amber",
                                text="Airbag deployment indicates possible structural/sensor damage."))
    if claim.get("estimated_repair_cost", 0) >= config.HIGH_VALUE_CLAIM_INR:
        escalations.append(dict(code="high_value", severity="amber",
                                text=f"High-value claim (≥ ₹{config.HIGH_VALUE_CLAIM_INR:,.0f}) - human sign-off required."))
    if conflict:
        escalations.append(dict(code="conflict", severity="amber",
                                text="Photos of the same vehicle disagree strongly on severity."))
    route = model_route
    hard = {"image_quality", "fraud", "low_confidence", "hidden_damage", "airbag"}
    if route == "fast_track" and any(e["code"] in hard for e in escalations):
        route = "assessor"           # unsure / risky claims never reach the fast track
    if any(e["code"] in {"low_confidence", "conflict"} for e in escalations) and route == "total_loss":
        route = "assessor"
    human = bool(escalations)
    return dict(route=route, route_name=config.TRACK_NAMES[route], model_route=model_route,
                probabilities=probs, expected_costs=ec, confidence=conf, threshold=threshold,
                escalations=escalations, human_review=human,
                decision_status="Pending human review" if human else "Auto-recommended (insurer confirms)")

def aggregate(photo_probs: list[dict], method="worst"):
    """Combine per-photo severity probabilities into one claim-level severity."""
    P = np.array([[p[c] for c in config.SEVERITY_LABELS] for p in photo_probs])
    score = P[:, 1] + 2 * P[:, 2]
    if method == "worst":
        agg = P[int(np.argmax(score))]
    elif method == "weighted":
        w = P.max(1); agg = (P * w[:, None]).sum(0) / w.sum()
    else:
        agg = P.mean(0)
    conflict = bool(len(P) > 1 and (score.max() - score.min()) > 1.2)
    return {c: float(agg[i]) for i, c in enumerate(config.SEVERITY_LABELS)}, conflict, score.tolist()

CATEGORY_FACTOR = {"scratch": 0.6, "dent": 1.0, "lamp_glass": 0.9, "bumper": 1.1, "panel_crush": 1.5}

def estimate_repair_cost(severity_score, vehicle_value, category="dent"):
    """ILLUSTRATIVE cost band from assumed per-severity costs (no cost model is trained:
    the public data has no repair-cost labels - paper gap 1)."""
    band = np.interp(severity_score, [0, 1, 2], [18_000, 85_000, 2_60_000])
    return float(round(band * CATEGORY_FACTOR.get(category, 1.0) * (0.7 + 0.3 * np.sqrt(vehicle_value / 6e5)), -2))

def hidden_damage_risk(severity_score, airbag, drivable, category="dent"):
    """Rule-based hidden-damage risk signal (paper gap 9) - not a trained model."""
    return float(np.clip(0.08 + 0.18 * severity_score + 0.25 * airbag + 0.12 * (1 - drivable)
                         + 0.10 * (category == "panel_crush"), 0, 1))
