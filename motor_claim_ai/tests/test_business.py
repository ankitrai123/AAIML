"""Unit tests for decision logic, ROI maths, routing explanations and validation.
Run:  pytest -q   (from motor_claim_ai/)"""
import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from business import decision_engine, roi_calculator, tradeoff_analysis
from models import claim_routing

P = lambda f, a, t: {"fast_track": f, "assessor": a, "total_loss": t}

def test_expected_cost_rule_picks_cheapest_track():
    d = decision_engine.decide(P(0.9, 0.08, 0.02), threshold=0.5)
    assert d["model_route"] == "fast_track" and d["route"] == "fast_track" and not d["human_review"]

def test_asymmetric_costs_beat_argmax():
    # fast-track is the most likely class, but a 30% chance of a total loss makes it too expensive
    d = decision_engine.decide(P(0.45, 0.25, 0.30), threshold=0.0)
    assert d["model_route"] != "fast_track"

def test_low_confidence_never_reaches_fast_track():
    d = decision_engine.decide(P(0.5, 0.3, 0.2), threshold=0.9)
    assert d["route"] == "assessor" and any(e["code"] == "low_confidence" for e in d["escalations"])

@pytest.mark.parametrize("claim,flag", [
    ({"hidden_damage_risk": 0.7}, "hidden_damage"), ({"airbag_deployed": 1}, "airbag")])
def test_risk_flags_block_fast_track(claim, flag):
    d = decision_engine.decide(P(0.98, 0.01, 0.01), claim, threshold=0.5)
    assert d["route"] == "assessor" and any(e["code"] == flag for e in d["escalations"])

def test_fraud_and_quality_escalate():
    d = decision_engine.decide(P(0.98, 0.01, 0.01), {}, threshold=0.5, quality=False, authenticity_flag=True)
    codes = {e["code"] for e in d["escalations"]}
    assert {"fraud", "image_quality"} <= codes and d["route"] == "assessor"

def test_aggregation_rules():
    photos = [{"minor": .8, "moderate": .15, "severe": .05}, {"minor": .05, "moderate": .15, "severe": .8}]
    worst, conflict, _ = decision_engine.aggregate(photos, "worst")
    mean, _, _ = decision_engine.aggregate(photos, "mean")
    assert worst["severe"] == pytest.approx(.8) and mean["severe"] == pytest.approx(.425) and conflict

def test_roi_identities():
    r = roi_calculator.compute({})
    m = r["monthly"]
    assert m["net"] == pytest.approx(m["processing_saving"] - m["error_cost"] + m["leakage_saving"] - m["run_cost"])
    assert r["annual_net"] == pytest.approx(12 * m["net"])
    assert 0 <= r["stp_rate"] <= 1 and 0 <= r["manual_review_share"] <= 1

def test_roi_zero_automation_has_no_processing_saving():
    r = roi_calculator.compute({"automation_share": 0})
    assert r["monthly"]["processing_saving"] == pytest.approx(0) and r["monthly"]["leakage_saving"] == pytest.approx(0)

def test_roi_leakage_modelled_separately():
    a = roi_calculator.compute({"ai_leakage_change": 0})
    b = roi_calculator.compute({"ai_leakage_change": 0.2})   # AI makes leakage worse
    assert a["monthly"]["processing_saving"] == b["monthly"]["processing_saving"]
    assert b["monthly"]["leakage_saving"] < 0

def test_scorecard_gate_excludes_weak_models():
    opts = [dict(id="a", name="cheap", f1=0.4, scores=dict(accuracy=1, speed=10, cost=10, explainability=10, scalability=10, feasibility=10)),
            dict(id="b", name="good", f1=0.7, scores=dict(accuracy=9, speed=5, cost=5, explainability=5, scalability=5, feasibility=5))]
    r = tradeoff_analysis.score({c: 1 for c in tradeoff_analysis.CRITERIA}, opts, min_f1=0.55)
    assert r["recommended"]["id"] == "b"

def test_routing_model_probabilities_and_shap_additivity():
    from explainability import shap_explainer
    # a claim consistent with how the pipeline builds features (severe photo, old low-value car,
    # repair estimate above the car's value, hidden-damage risk from the rule)
    claim = {"damage_severity_score": 1.9, "damage_category": "panel_crush", "vehicle_age": 9, "vehicle_market_value": 190000,
             "estimated_repair_cost": 240000, "hidden_damage_risk": 0.63, "num_photos": 3}
    p = claim_routing.predict_proba(claim)
    assert sum(p.values()) == pytest.approx(1, abs=1e-5)
    r = shap_explainer.local(claim, "xgboost", "tree", "total_loss")
    assert r["base_value"] + sum(c["shap"] for c in r["contributions"]) == pytest.approx(r["prediction_raw"], abs=1e-3)
    assert max(p, key=p.get) == "total_loss"
    assert p["fast_track"] < 0.10

def test_routing_model_in_distribution_total_loss_bucket():
    # on generated claims with a severe score and repair estimate above vehicle value,
    # the model should rarely suggest fast track
    import pandas as pd
    d = pd.read_csv(config.DATA / "sample_claims.csv")
    s = d[(d.damage_severity_score >= 1.8) & (d.repair_to_value_ratio > 1)]
    P = claim_routing.load("xgboost").predict_proba(claim_routing.to_matrix(s))
    assert P[:, config.TRACKS.index("fast_track")].mean() < 0.06
    assert P[:, config.TRACKS.index("total_loss")].mean() > 0.7

def test_counterfactual_uses_defaults_not_zeros():
    from explainability import counterfactual
    f = counterfactual.nearest_flips({"estimated_repair_cost": 35000})
    for x in f["flips"]:
        assert x["relative_change"] > 0

def test_quality_check_flags_blur_and_dark():
    from utils import validation
    rng = np.random.default_rng(0)
    sharp = (rng.random((400, 400, 3)) * 255).astype(np.uint8)
    dark = np.full((400, 400, 3), 20, np.uint8)
    assert validation.quality(sharp)["checks"][1]["ok"]
    q = validation.quality(dark)
    assert not q["checks"][1]["ok"] and not q["passed"]

def test_file_validation():
    from utils import validation
    assert validation.check_file("x.exe", 10) and validation.check_file("x.jpg", 10) is None
    assert validation.check_file("x.jpg", 50 * 1024 * 1024)
