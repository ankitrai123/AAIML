"""Pre-computed results, so a presentation never waits on a slow CPU.

Two caches, both holding REAL outputs of the deployed models (computed earlier with the
same model files, not invented):
  photos/  per-photo image-model outputs (CNN probabilities, baseline, Grad-CAM) for the
           sample photos, keyed by the photo's bytes - an assessment that uses sample photos
           skips the slow image step; quality checks, routing, decision and audit still run live.
  api/     explainability responses (SHAP, LIME, IG, PDP, what-if ...) keyed by the exact
           request - repeat requests and the shipped defaults return instantly.
Keys include the model version, so retrained models never read stale results.
Responses served from here carry cached=True so the UI can say so.
"""
import hashlib, json, threading
import config

ROOT = config.DATA / "precomputed"
_mem, _lock = {}, threading.Lock()

def _version():
    from models import model_loader
    return f"{config.MODEL_VERSION}|{model_loader.deployed_cnn_name()}"

def key(kind, payload) -> str:
    raw = json.dumps(dict(v=_version(), p=payload), sort_keys=True, default=str)
    return f"{kind}/{hashlib.sha1(raw.encode('utf-8')).hexdigest()}"

def get(k):
    with _lock:
        if k in _mem:
            return _mem[k]
    p = ROOT / f"{k}.json"
    if p.exists():
        try:
            v = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None
        with _lock:
            _mem[k] = v
        return v
    return None

def put(k, value, persist=True):
    with _lock:
        _mem[k] = value
    if persist:
        p = ROOT / f"{k}.json"
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(value, separators=(",", ":")), encoding="utf-8")
        except OSError:
            pass                     # read-only folder: memory cache still works

def photo_key(data: bytes) -> str:
    return key("photos", hashlib.sha1(data).hexdigest())
