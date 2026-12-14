"""End-to-end triage pipeline (paper Figure: 5 steps, 3 tracks).

assess() takes the claimant's photos + first-notice facts and returns every
intermediate result so the UI can show (and explain) each stage separately.
AI prediction stages and the business decision stage are kept apart."""
import json, time, uuid, datetime as dt
import numpy as np
import config
from utils import validation
from utils.image_processing import decode, to_model_input, jpg_b64, overlay, region_box
from models import severity_classifier, damage_detection, claim_routing, model_loader
from utils import result_cache
from business import decision_engine
from explainability.gradcam import gradcam

AUDIT = config.DATA / "audit_log.jsonl"

def assess(files, info: dict, aggregation="worst", threshold=None, routing_model=None, save_uploads=True,
           sample_names=(), log_it=True):
    t0 = time.time(); stages = []
    photos, hashes = [], []
    precomputed_ms = 0.0          # image-step time measured when the cached sample results were computed
    def stage(name, t):
        stages.append(dict(stage=name, ms=round((time.time() - t) * 1000, 1)))
    for fname, data in files:
        t = time.time()
        err = validation.check_file(fname, len(data))
        if err:
            photos.append(dict(name=fname, error=err)); continue
        try:
            bgr = decode(data)
        except Exception:
            photos.append(dict(name=fname, error="File could not be read as an image.")); continue
        q = validation.quality(bgr, hashes); hashes.append(validation.imagehash.hex_to_hash(q["phash"]))
        stage(f"quality:{fname}", t)
        t = time.time()
        is_sample = fname in sample_names
        ck = result_cache.photo_key(data); hit = result_cache.get(ck)
        x = to_model_input(bgr)
        if hit:                                   # image-model outputs computed earlier by the same models
            sev, base, cam, box = hit["sev"], hit["base"], hit["cam"], hit["box"]
            precomputed_ms += float(hit.get("ms", 0))
            label, conf, score = severity_classifier.summarise(sev["probs"])
            stage(f"severity+gradcam (pre-computed):{fname}", t)
        else:
            t_img = time.time()
            sev = severity_classifier.predict_cnn(bgr)
            base = severity_classifier.predict_baseline(bgr)
            stage(f"severity:{fname}", t)
            label, conf, score = severity_classifier.summarise(sev["probs"])
            cam = None; box = None
            if sev["mode"] == "trained":
                t = time.time()
                _, model = model_loader.load_cnn(sev["model"])
                g = gradcam(model, x, config.SEVERITY_LABELS.index(label))
                cam = jpg_b64(overlay(x, g["heatmap"])); box = region_box(g["heatmap"])
                stage(f"gradcam:{fname}", t)
            if sev["mode"] == "trained":
                result_cache.put(ck, dict(sev=sev, base=base, cam=cam, box=box, ms=round((time.time() - t_img) * 1000, 1)),
                                 persist=is_sample)
        token = f"sample:{fname}" if is_sample else None
        if save_uploads and not is_sample:
            token = uuid.uuid4().hex[:12]
            (config.UPLOADS / f"{token}.jpg").write_bytes(
                __import__("cv2").imencode(".jpg", bgr)[1].tobytes())
        det = damage_detection.detect(bgr, box, info.get("damage_category"), info.get("component"))
        b_label, b_conf, b_score = severity_classifier.summarise(base["probs"])
        photos.append(dict(name=fname, token=token, cached=bool(hit), original=jpg_b64(x), gradcam=cam, region=box, quality=q,
                           severity=dict(label=label, confidence=conf, score=score, **sev),
                           baseline=dict(label=b_label, confidence=b_conf, score=b_score, probs=base["probs"],
                                         model=base["model"]),
                           detection=det))
    ok = [p for p in photos if "error" not in p]
    if not ok:
        return dict(ok=False, photos=photos, error="No valid photo to assess.")
    # step 4: one score per claim
    t = time.time()
    agg_probs, conflict, scores = decision_engine.aggregate([p["severity"]["probs"] for p in ok], aggregation)
    s_label, s_conf, s_score = severity_classifier.summarise(agg_probs)
    value = float(info.get("vehicle_market_value") or 5_00_000)
    cat = info.get("damage_category") or {"minor": "dent", "moderate": "bumper", "severe": "panel_crush"}[s_label]
    airbag = int(info.get("airbag_deployed") or 0); drivable = int(info.get("vehicle_drivable", 1))
    est = float(info.get("estimated_repair_cost") or decision_engine.estimate_repair_cost(s_score, value, cat))
    hidden = decision_engine.hidden_damage_risk(s_score, airbag, drivable, cat)
    qual = float(np.mean([p["quality"]["quality_score"] for p in ok]))
    claim = dict(damage_severity_score=s_score, damage_category=cat, estimated_repair_cost=est,
                 vehicle_age=float(info.get("vehicle_age") or 5), vehicle_market_value=value,
                 hidden_damage_risk=hidden, airbag_deployed=airbag, vehicle_drivable=drivable,
                 image_quality=qual, num_photos=len(ok), prior_claims=int(info.get("prior_claims") or 0))
    stage("aggregate", t)
    t = time.time()
    r_probs = claim_routing.predict_proba(claim, routing_model)
    decision = decision_engine.decide(r_probs, claim, threshold=threshold,
                                      quality=all(all(c["ok"] for c in p["quality"]["checks"][:4]) for p in ok),
                                      authenticity_flag=any(p["quality"]["authenticity_flag"] for p in ok),
                                      conflict=conflict)
    stage("routing+decision", t)
    total = (time.time() - t0) * 1000
    ref = info.get("claim_ref") or f"MC-{dt.datetime.now():%y%m%d}-{uuid.uuid4().hex[:5].upper()}"
    result = dict(ok=True, claim_ref=ref, photos=photos,
                  severity=dict(label=s_label, confidence=s_conf, score=s_score, probs=agg_probs,
                                aggregation=aggregation, photo_scores=scores, conflict=conflict,
                                mode=ok[0]["severity"]["mode"], model=ok[0]["severity"]["model"]),
                  claim=claim, claim_sources=dict(
                      estimated_repair_cost="entered" if info.get("estimated_repair_cost") else
                      "illustrative estimate (assumed cost bands)",
                      hidden_damage_risk="rule-based signal", damage_category=
                      "claimant-reported" if info.get("damage_category") else "default for predicted severity"),
                  decision=decision, timing=dict(total_ms=round(total, 1), stages=stages,
                                                 within_90s=total + precomputed_ms < 90_000,
                                                 precomputed_photos=sum(1 for p in ok if p.get("cached")),
                                                 precomputed_ms=round(precomputed_ms, 1)),
                  model_version=config.MODEL_VERSION, routing_model=routing_model or config.DEPLOYED_ROUTING_MODEL)
    result["narratives"] = narratives(result)
    if log_it:
        log(result)
    return result

def _inr(v):
    return f"₹{v:,.0f}"

def narratives(r):
    d, s, c = r["decision"], r["severity"], r["claim"]
    route = d["route_name"]; probs = d["probabilities"]
    reasons = []
    if s["label"] == "minor": reasons.append("the visible damage looks minor")
    elif s["label"] == "moderate": reasons.append("the visible damage looks moderate")
    else: reasons.append("the visible damage looks severe")
    ratio = c["estimated_repair_cost"] / c["vehicle_market_value"]
    reasons.append(f"the estimated repair cost is {ratio:.0%} of the vehicle's value")
    if c["hidden_damage_risk"] >= 0.5: reasons.append("there is a high risk of hidden structural damage")
    manager = dict(
        why=f"Routed to {route}: " + "; ".join(reasons) + ".",
        factors=[f"Severity: {s['label']} ({s['confidence']:.0%} photo-model confidence)",
                 f"Estimated repair cost: {_inr(c['estimated_repair_cost'])} vs vehicle value {_inr(c['vehicle_market_value'])}",
                 f"Hidden-damage risk: {c['hidden_damage_risk']:.0%}",
                 f"Routing probabilities: fast-track {probs['fast_track']:.0%}, assessor {probs['assessor']:.0%}, total-loss {probs['total_loss']:.0%}"],
        financial=f"Expected misrouting cost on this track: {_inr(d['expected_costs'][d['route']])} "
                  f"(vs {_inr(min(v for k, v in d['expected_costs'].items() if k != d['route']))} for the next-best track).",
        manual="Yes - " + "; ".join(e["text"] for e in d["escalations"]) if d["human_review"] else
               "No escalation condition triggered; the insurer still confirms the settlement.")
    assessor = dict(
        components=[p["detection"]["component"] or "Not identified by the model (no component labels)" for p in r["photos"] if "error" not in p][:1],
        severity=f"{s['label'].title()} - per-photo severity scores {', '.join(f'{x:.2f}' for x in s['photo_scores'])} (0=minor, 2=severe)",
        verify=["Check the highlighted attention region on each photo",
                "Inspect for structural / sensor damage behind the visible panel" if c["hidden_damage_risk"] >= 0.3 else
                "Confirm no damage outside the photographed area"],
        evidence=["Close-up of the damaged panel", "Photo of the VIN plate and odometer"] +
                 (["Retake photos in better light"] if any(e["code"] == "image_quality" for e in d["escalations"]) else []),
        uncertain=f"Photo model is {s['confidence']:.0%} confident; routing model top probability {d['confidence']:.0%}. "
                  "Category and component are not predicted by the model.")
    nxt = {"fast_track": "We can settle your claim from the photos. You should receive an offer shortly.",
           "assessor": "A surveyor will contact you to arrange an inspection of your vehicle.",
           "total_loss": "Because the damage may cost close to your car's value, a specialist will review your claim."}
    customer = dict(
        damage=f"We can see {s['label']} damage on your vehicle.",
        why={"fast_track": "Your damage looks small and clearly visible, so no inspection is needed.",
             "assessor": "We'd like an expert to take a closer look to make sure nothing is hidden behind the visible damage.",
             "total_loss": "The repair may cost close to what your car is worth, so we need to review the options with you."}[d["route"]],
        next=nxt[d["route"]], status=d["decision_status"])
    return dict(manager=manager, assessor=assessor, customer=customer)

def log(r, override=None):
    entry = dict(ts=dt.datetime.now().isoformat(timespec="seconds"), claim_ref=r["claim_ref"],
                 model_version=r["model_version"], severity=r["severity"]["label"],
                 prediction=r["decision"]["model_route"], confidence=round(r["decision"]["confidence"], 3),
                 route=r["decision"]["route"], explanation="Grad-CAM + TreeSHAP",
                 escalations=[e["code"] for e in r["decision"]["escalations"]],
                 human_override=override, status=r["decision"]["decision_status"])
    with open(AUDIT, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")

def audit_entries(limit=200):
    if not AUDIT.exists():
        return []
    rows = [json.loads(l) for l in AUDIT.read_text(encoding="utf-8").splitlines() if l.strip()]
    return rows[-limit:][::-1]

def override(claim_ref, new_route, reviewer, reason):
    rows = [json.loads(l) for l in AUDIT.read_text(encoding="utf-8").splitlines() if l.strip()] if AUDIT.exists() else []
    for r in rows:
        if r["claim_ref"] == claim_ref:
            r["human_override"] = dict(route=new_route, reviewer=reviewer, reason=reason,
                                       ts=dt.datetime.now().isoformat(timespec="seconds"))
            r["status"] = f"Human decision: {config.TRACK_NAMES.get(new_route, new_route)}"
    AUDIT.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return any(r["claim_ref"] == claim_ref for r in rows)
