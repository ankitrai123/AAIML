"""The Ninety-Second Claim - Flask application.

Run:  python app.py   (then open http://localhost:5000)
"""
import json, os, functools, traceback, threading, time
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
from flask import Flask, render_template, request, jsonify, abort, send_from_directory
import config
from models import model_loader, claim_routing
from business import roi_calculator, tradeoff_analysis, decision_engine
from utils.helpers import to_json

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 60 * 1024 * 1024
config.UPLOADS.mkdir(exist_ok=True)

# (url slug, title, icon, presentation act, template)
PAGES = [
    ("overview", "Executive Overview", "speedometer2", "Act 1 · Business problem", "overview.html"),
    ("problem", "Problem Definition", "exclamation-diamond", "Act 1 · Business problem", "problem.html"),
    ("screening", "AI Model Screening", "funnel", "Act 2 · AI solution", "model_screening.html"),
    ("demo", "Live AI Demonstration", "camera", "Act 3 · Live product", "live_demo.html"),
    ("mobile", "Mobile Customer Experience", "phone", "Act 3 · Live product", "mobile_demo.html"),
    ("xai", "Explainable AI Studio", "eye", "Act 4 · Explainability & trust", "explainability.html"),
    ("tradeoff", "Trade-off Analysis", "sliders", "Act 5 · Business decision", "tradeoff.html"),
    ("impact", "Business Impact & ROI", "graph-up-arrow", "Act 5 · Business decision", "business_impact.html"),
    ("pipeline", "AI Decision Pipeline", "diagram-3", "Act 5 · Business decision", "pipeline.html"),
    ("governance", "Responsible AI & Governance", "shield-check", "Act 5 · Business decision", "governance.html"),
]

@app.context_processor
def inject():
    return dict(PAGES=PAGES, config=config)

def page(slug):
    # single-page shell: every section is rendered once so presentation mode can stay
    # full-screen while the presenter moves between sections
    return render_template("base.html", slug=slug)

@app.route("/")
@app.route("/overview")
def overview(): return page("overview")

for _slug in [p[0] for p in PAGES[1:]]:
    app.add_url_rule(f"/{_slug}", _slug, functools.partial(page, _slug))

def api(fn):
    @functools.wraps(fn)
    def wrap(*a, **k):
        try:
            return jsonify(to_json(fn(*a, **k)))
        except ValueError as e:
            traceback.print_exc()          # show the cause in the server window too
            return jsonify(error=str(e)), 400
        except Exception as e:
            traceback.print_exc()
            return jsonify(error=f"{type(e).__name__}: {e}"), 500
    return wrap

def body():
    return request.get_json(silent=True) or {}

def cacheable(fn):
    """Serve a pre-computed result for an identical request (see utils/result_cache.py).
    Requests about an uploaded photo are never persisted."""
    @functools.wraps(fn)
    def wrap(*a, **k):
        from utils import result_cache
        b = dict(body())
        tok = str(b.get("token") or "")
        if tok.startswith("sample:"):
            b.pop("token"); b["sample"] = tok.split(":", 1)[1]
        elif tok:
            return fn(*a, **k)
        ck = result_cache.key("api", dict(path=request.path, args=sorted(request.args.items()), body=b))
        hit = result_cache.get(ck)
        if hit is not None:
            return dict(hit, cached=True) if isinstance(hit, dict) else hit
        out = to_json(fn(*a, **k))
        result_cache.put(ck, out)
        return out
    return wrap

# ---------------------------------------------------------------- data
@app.get("/api/metrics")
@api
def api_metrics():
    m = model_loader.metrics()
    m["deployed_cnn"] = model_loader.deployed_cnn_name()
    return m

@app.post("/api/metrics/override")
@api
def api_override_metrics():
    data = body()
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    (config.ARTIFACTS / "metrics_overrides.json").write_text(json.dumps(data, indent=2), encoding="utf-8")
    return dict(saved=True, keys=list(data))

@app.get("/api/overview")
@api
def api_overview():
    m = model_loader.metrics(); pipe = m["pipeline"]; sc = pipe.get("scenarios", {})
    cur, dfr = sc.get("current_practice", {}), sc.get("cnn_deferral", {})
    import pandas as pd
    df = pd.read_csv(config.DATA / "sample_claims.csv")
    cnn = m["cnn"].get(model_loader.deployed_cnn_name() or "", {})
    return dict(
        measured=dict(
            image_model=model_loader.deployed_cnn_name(), image_f1=cnn.get("test", {}).get("f1_macro"),
            image_qwk=cnn.get("test", {}).get("qwk"), image_accuracy=cnn.get("test", {}).get("accuracy"),
            baseline_f1=m["baseline"].get("logreg", {}).get("test", {}).get("f1_macro"),
            photos_test=m["audit"].get("new_split_images", {}).get("test"),
            severity_test=m["audit"].get("class_counts", {}).get("test")),
        replay=dict(n=pipe.get("n_claims"), current=cur, ai=dfr, cnn=sc.get("cnn"), latency=pipe.get("latency_seconds"),
                    mean_conf=None),
        synthetic=dict(claims=len(df), track_mix=df.correct_track.value_counts(normalize=True).to_dict(),
                       severity_mix=df.true_severity.value_counts(normalize=True).to_dict(),
                       category_mix=df.damage_category.value_counts().to_dict()),
        roi=roi_calculator.compute({}))

@app.get("/api/samples")
@api
def api_samples():
    return json.loads((config.DATA / "samples.json").read_text(encoding="utf-8"))

# ---------------------------------------------------------------- live assessment
def _info_from_form(f):
    num = lambda k: float(f[k]) if f.get(k) not in (None, "") else None
    return dict(vehicle_market_value=num("vehicle_market_value"), vehicle_age=num("vehicle_age"),
                estimated_repair_cost=num("estimated_repair_cost"), airbag_deployed=int(f.get("airbag_deployed", 0) or 0),
                vehicle_drivable=int(f.get("vehicle_drivable", 1) or 1), prior_claims=num("prior_claims"),
                damage_category=f.get("damage_category") or None, component=f.get("component") or None,
                claim_ref=f.get("claim_ref") or None)

@app.post("/api/assess")
@api
def api_assess():
    import pipeline
    files = [(f.filename, f.read()) for f in request.files.getlist("photos") if f.filename]
    sample_names = set()
    for s in request.form.getlist("samples"):
        p = config.BASE / "static" / "images" / "samples" / os.path.basename(s)
        if p.exists():
            files.append((p.name, p.read_bytes())); sample_names.add(p.name)
    if not files:
        raise ValueError("Please add at least one photo.")
    if len(files) > 8:
        raise ValueError("At most 8 photos per claim.")
    thr = request.form.get("threshold"); agg = request.form.get("aggregation", "worst")
    return pipeline.assess(files, _info_from_form(request.form), aggregation=agg,
                           threshold=float(thr) if thr else None,
                           routing_model=request.form.get("routing_model") or None,
                           sample_names=sample_names, log_it=request.form.get("preview") != "1")

@app.post("/api/quality")
@api
def api_quality():
    from utils import validation
    from utils.image_processing import decode
    f = request.files.get("photo")
    if not f:
        raise ValueError("No photo")
    data = f.read(); err = validation.check_file(f.filename, len(data))
    if err:
        return dict(ok=False, error=err)
    return dict(ok=True, **validation.quality(decode(data)))

# ---------------------------------------------------------------- explainability
def _image_from_request(d):
    from utils.image_processing import to_model_input
    import cv2
    tok = str(d.get("token") or "")
    if tok.startswith("sample:"):
        p = config.BASE / "static" / "images" / "samples" / os.path.basename(tok.split(":", 1)[1])
    elif tok:
        p = config.UPLOADS / f"{os.path.basename(tok)}.jpg"
    else:
        p = config.BASE / "static" / "images" / "samples" / os.path.basename(d.get("sample", "moderate_1.jpg"))
    if not p.exists():
        raise ValueError("Image not found - upload a photo in the Live Demo or pick a sample.")
    bgr = cv2.imread(str(p))
    return bgr, to_model_input(bgr)

@app.post("/api/xai/image")
@api
@cacheable
def api_xai_image():
    import time
    from utils.image_processing import jpg_b64, overlay, diverging_rgb, heat_rgb
    from models import severity_classifier
    d = body(); method = d.get("method", "gradcam")
    model_name = d.get("model") or model_loader.deployed_cnn_name()
    bgr, x = _image_from_request(d)
    t = time.time()
    if method == "baseline_linear":
        pred = severity_classifier.predict_baseline(bgr)
        cls = d.get("class") or max(pred["probs"], key=pred["probs"].get)
        from explainability.shap_explainer import baseline_image_linear
        r = baseline_image_linear(np.array(pred["features"], np.float32), config.SEVERITY_LABELS.index(cls))
        return dict(method=method, class_name=cls, probs=pred["probs"], original=jpg_b64(x), seconds=time.time() - t,
                    model="Logistic regression (hand-crafted features)", **r)
    pred = severity_classifier.predict_cnn(bgr, model_name)
    if pred["mode"] != "trained":
        raise ValueError("No trained CNN available - image explanations need a trained model.")
    cls = d.get("class") or max(pred["probs"], key=pred["probs"].get)
    k = config.SEVERITY_LABELS.index(cls)
    _, model = model_loader.load_cnn(model_name)
    out = dict(method=method, class_name=cls, probs=pred["probs"], model=model_name, original=jpg_b64(x))
    if method == "gradcam":
        from explainability.gradcam import gradcam
        g = gradcam(model, x, k)
        out.update(heatmap=jpg_b64(heat_rgb(g["heatmap"])), overlay=jpg_b64(overlay(x, g["heatmap"])),
                   layer=g["layer"], kind="attention")
    elif method == "integrated_gradients":
        from explainability.integrated_gradients import integrated_gradients
        import cv2
        g = integrated_gradients(model, x, k)
        a = cv2.GaussianBlur(g["attribution"], (0, 0), 3)
        pos = np.clip(a, 0, None); pos = pos / (pos.max() or 1)
        out.update(heatmap=jpg_b64(diverging_rgb(a)), overlay=jpg_b64(overlay(x, pos)),
                   completeness_gap=g["completeness_gap"], kind="attribution")
    elif method in ("shap_partition", "shap_gradient"):
        from explainability import shap_explainer
        g = shap_explainer.image_partition(model, x, k, int(d.get("max_evals", 300))) if method == "shap_partition" \
            else shap_explainer.image_gradient(model, x, k)
        a = g["attribution"]; pos = np.clip(a, 0, None); pos = pos / (pos.max() or 1)
        out.update(heatmap=jpg_b64(diverging_rgb(a)), overlay=jpg_b64(overlay(x, pos)), kind="shapley",
                   **{kk: v for kk, v in g.items() if kk != "attribution"})
    elif method == "lime":
        from explainability import lime_explainer
        g = lime_explainer.image(model, x, k, int(d.get("num_samples", 300)))
        a = g["attribution"]; pos = np.clip(a, 0, None); pos = pos / (pos.max() or 1)
        out.update(heatmap=jpg_b64(diverging_rgb(a)), overlay=jpg_b64(overlay(x, pos)), kind="surrogate",
                   **{kk: v for kk, v in g.items() if kk != "attribution"})
    else:
        raise ValueError(f"Unknown image method {method}")
    out["seconds"] = time.time() - t
    return out

COMPAT = {  # model -> methods that are technically compatible
    "cnn": ["gradcam", "integrated_gradients", "shap_gradient", "shap_partition", "lime"],
    "image_logreg": ["baseline_linear"],
    "xgboost": ["tree", "kernel", "lime"], "random_forest": ["tree", "kernel", "lime"],
    "logreg": ["linear", "kernel", "lime"],
}

@app.get("/api/xai/compat")
@api
def api_compat():
    return COMPAT

@app.post("/api/xai/routing/local")
@api
@cacheable
def api_routing_local():
    from explainability import shap_explainer, lime_explainer
    d = body(); claim = d.get("claim", {}); model = d.get("model", "xgboost"); method = d.get("method")
    if method == "lime":
        return lime_explainer.tabular(claim, model, d.get("class"))
    if method and method not in COMPAT.get(model, []):
        raise ValueError(f"{method} is not compatible with {model}.")
    return shap_explainer.local(claim, model, method, d.get("class"))

@app.get("/api/xai/routing/global")
@api
@cacheable
def api_routing_global():
    from explainability import shap_explainer
    model = request.args.get("model", "xgboost"); method = request.args.get("method") or None
    g = shap_explainer.global_summary(model, method)
    return {k: v for k, v in g.items() if not k.startswith("_")}

@app.get("/api/xai/routing/dependence")
@api
@cacheable
def api_routing_dependence():
    from explainability import shap_explainer
    return shap_explainer.dependence(request.args.get("feature", "estimated_repair_cost"),
                                     request.args.get("class", "assessor"), request.args.get("model", "xgboost"),
                                     request.args.get("color_by") or None)

@app.post("/api/xai/pdp")
@api
@cacheable
def api_pdp():
    from explainability.shap_explainer import claims, split
    d = body(); f = d.get("feature", "estimated_repair_cost"); cls = d.get("class", "assessor")
    model = claim_routing.load(d.get("model", "xgboost"))
    df = claims().iloc[split()["test"][:150]].copy()
    lo, hi = np.percentile(df[f], 2), np.percentile(df[f], 98)
    grid = np.linspace(lo, hi, 25); k = config.TRACKS.index(cls); ice = []
    for v in grid:
        dd = df.copy(); dd[f] = v
        ice.append(model.predict_proba(claim_routing.to_matrix(dd))[:, k])
    ice = np.array(ice).T
    return dict(feature=f, label=claim_routing.LABELS[f], class_name=cls, grid=grid.tolist(),
                pdp=ice.mean(0).tolist(), ice=ice[:30].tolist())

@app.get("/api/xai/permutation")
@api
@cacheable
def api_permutation():
    m = model_loader.metrics()
    return dict(routing={k: v["permutation_importance"] for k, v in m["routing"].items()},
                image={k: v["permutation_importance"] for k, v in m["baseline"].items()})

@app.post("/api/whatif")
@api
@cacheable
def api_whatif():
    from explainability import counterfactual
    d = body()
    return counterfactual.compare(d["original"], d["modified"], d.get("model"))

@app.post("/api/whatif/flips")
@api
@cacheable
def api_flips():
    from explainability import counterfactual
    d = body()
    return counterfactual.nearest_flips(d["claim"], d.get("model"))

@app.post("/api/route")
@api
def api_route():
    d = body(); claim = claim_routing.complete(d.get("claim", {}))
    p = claim_routing.predict_proba(claim, d.get("model"))
    return decision_engine.decide(p, claim, threshold=d.get("threshold"), cost_table=d.get("cost_table"))

@app.get("/api/threshold")
@api
@cacheable
def api_threshold():
    return model_loader.metrics()["pipeline"].get("threshold_sweep", [])

# ---------------------------------------------------------------- business
@app.get("/api/tradeoff")
@api
def api_tradeoff():
    return dict(candidates=tradeoff_analysis.candidates(), criteria=tradeoff_analysis.CRITERIA_LABELS,
                process=tradeoff_analysis.PROCESS_OPTIONS)

@app.post("/api/scorecard")
@api
def api_scorecard():
    d = body()
    opts = tradeoff_analysis.candidates()
    for o in opts:   # presenter edits of assumption scores
        o["scores"].update({k: float(v) for k, v in d.get("overrides", {}).get(o["id"], {}).items()})
    return tradeoff_analysis.score(d.get("weights", {}), opts, d.get("min_f1"))

@app.post("/api/roi")
@api
def api_roi():
    d = body()
    return dict(result=roi_calculator.compute(d), sensitivity=roi_calculator.sensitivity(d),
                scenarios=roi_calculator.scenarios(d))

# ---------------------------------------------------------------- governance
@app.get("/api/audit")
@api
def api_audit():
    import pipeline
    return pipeline.audit_entries()

@app.post("/api/audit/override")
@api
def api_audit_override():
    import pipeline
    d = body()
    if d.get("route") not in config.TRACKS:
        raise ValueError("Unknown route")
    if not pipeline.override(d.get("claim_ref"), d["route"], d.get("reviewer", "Claims manager"), d.get("reason", "")):
        raise ValueError("Claim reference not found in audit log")
    return dict(ok=True)

@app.errorhandler(413)
def too_large(e):
    return jsonify(error="Upload too large (max 60 MB per request)."), 413

@app.errorhandler(404)
def nf(e):
    if request.path.startswith("/api/"):
        return jsonify(error="Not found"), 404
    return render_template("base.html", slug="overview"), 404

def warm_up():
    """Load the models once at start-up so the first assessment is fast, and report any
    loading problem in the server window instead of on the first click."""
    try:
        t = time.time()
        import numpy as np
        from models import severity_classifier, claim_routing
        severity_classifier.predict_cnn(np.full((256, 256, 3), 128, np.uint8))
        severity_classifier.predict_baseline(np.full((256, 256, 3), 128, np.uint8))
        claim_routing.predict_proba({})
        print(f" * Models ready ({time.time() - t:.0f} s) - open http://127.0.0.1:{os.environ.get('PORT', 5000)}", flush=True)
    except Exception:
        print(" * MODEL WARM-UP FAILED - the app will open, but assessments will fail. Details:", flush=True)
        traceback.print_exc()

if __name__ == "__main__":
    print(" * Loading models (first start can take a minute)...", flush=True)
    threading.Thread(target=warm_up, daemon=True).start()
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False, threaded=True)
