"""Weighted decision matrix. ML criteria for trained models are derived from measured
metrics; criteria that cannot be measured here (cost, regulatory fit, ...) are
presenter-editable assumption scores on a 1-10 scale."""
from models import model_loader

CRITERIA = ["accuracy", "speed", "cost", "explainability", "scalability", "feasibility"]
CRITERIA_LABELS = dict(accuracy="Prediction performance", speed="Processing speed", cost="Implementation cost",
                       explainability="Explainability", scalability="Scalability",
                       feasibility="Deployment feasibility")

def _scale(v, lo, hi):
    return round(1 + 9 * max(0.0, min(1.0, (v - lo) / (hi - lo))), 1)

def candidates():
    m = model_loader.metrics(); out = []
    for k, label in (("logreg", "Logistic Regression (hand-crafted features)"),
                     ("random_forest", "Random Forest (hand-crafted features)")):
        if k in m["baseline"]:
            t = m["baseline"][k]
            out.append(dict(id=f"A_{k}", family="A", name=label, measured=True, f1=t["test"]["f1_macro"],
                            ms=t["inference_ms_per_image"], size=t["model_size_mb"],
                            scores=dict(explainability=8 if k == "logreg" else 6, cost=9, scalability=9,
                                        feasibility=9)))
    names = dict(mobilenet_v2="MobileNetV2 (transfer learning)", efficientnet_b0="EfficientNet-B0 (transfer learning)",
                 resnet50="ResNet-50 (transfer learning)", convnext_tiny="ConvNeXt-Tiny (transfer learning)")
    hw = dict(mobilenet_v2=(6, 8, 8), efficientnet_b0=(6, 7, 8), resnet50=(5, 6, 6), convnext_tiny=(5, 5, 6))
    for k, t in m["cnn"].items():
        e, c, s = hw.get(k, (5, 6, 6))
        out.append(dict(id=f"B_{k}", family="B", name=names.get(k, k), measured=True, f1=t["test"]["f1_macro"],
                        ms=t["inference_ms_per_image"], size=t["model_size_mb"],
                        scores=dict(explainability=e, cost=c, scalability=s, feasibility=7 if k != "convnext_tiny" else 6)))
    out.append(dict(id="C_vlm", family="C", name="Vision Transformer / Vision-Language Model", measured=False,
                    f1=None, ms=None, size=None,
                    scores=dict(accuracy=7, speed=3, explainability=5, cost=3, scalability=4, feasibility=3),
                    note="Not trained here (no GPU, weights not reachable). Scores are ASSUMPTIONS."))
    measured = [c for c in out if c["measured"]]
    if measured:
        f1s = [c["f1"] for c in measured]; mss = [c["ms"] for c in measured]
        for c in measured:
            c["scores"]["accuracy"] = _scale(c["f1"], min(f1s) - 0.05, max(f1s) + 0.02)
            c["scores"]["speed"] = _scale(-c["ms"], -max(mss) * 1.1, -min(mss) * 0.5)
    return out

def score(weights: dict, options=None, min_f1=None):
    """Weighted score, after a minimum-performance gate: a model that cannot read photos
    well enough is not eligible however cheap or explainable it is. Unmeasured models
    (Model C) cannot pass a measured gate."""
    opts = options or candidates()
    min_f1 = 0.55 if min_f1 is None else float(min_f1)
    tw = sum(max(0, float(weights.get(c, 0))) for c in CRITERIA) or 1
    for o in opts:
        o["weighted"] = round(sum(o["scores"].get(c, 0) * max(0, float(weights.get(c, 0))) for c in CRITERIA) / tw, 2)
        o["eligible"] = o["f1"] is not None and o["f1"] >= min_f1
    opts.sort(key=lambda o: (-o["eligible"], -o["weighted"]))
    eligible = [o for o in opts if o["eligible"]] or opts
    best = eligible[0]
    top_acc = max(opts, key=lambda o: o["scores"].get("accuracy", 0))
    why = f"{best['name']} has the highest weighted score ({best['weighted']}/10) among models that pass the " \
          f"minimum macro-F1 gate of {min_f1:.2f}."
    top_any = max(opts, key=lambda o: o["weighted"])
    if top_any["id"] != best["id"]:
        why += f" {top_any['name']} scores higher overall ({top_any['weighted']}) but fails the performance gate" + \
               (" (not measured)." if top_any["f1"] is None else f" (F1 {top_any['f1']:.2f}).")
    if top_acc["id"] != best["id"]:
        why += (f" Note: {top_acc['name']} scores higher on prediction performance alone, but loses on the other "
                f"weighted criteria - the most accurate model is not automatically the best business choice.")
    return dict(ranking=opts, recommended=best, explanation=why, criteria=CRITERIA_LABELS, min_f1=min_f1)

# Process-level options (paper section 6.5 comparison) - assumption scores, editable in UI
PROCESS_OPTIONS = {
    "Traditional manual": dict(accuracy=7, speed=2, cost=8, explainability=8, scalability=3, feasibility=10,
                               human=10, hidden_risk=8, cx=3, governance=9, opex=3),
    "ML baseline": dict(accuracy=4, speed=9, cost=9, explainability=8, scalability=9, feasibility=8,
                        human=4, hidden_risk=3, cx=7, governance=7, opex=9),
    "Deep learning": dict(accuracy=6, speed=8, cost=6, explainability=5, scalability=8, feasibility=6,
                          human=3, hidden_risk=4, cx=8, governance=5, opex=8),
    "Human-assisted AI": dict(accuracy=8, speed=7, cost=5, explainability=7, scalability=7, feasibility=7,
                              human=6, hidden_risk=7, cx=8, governance=9, opex=7),
}
