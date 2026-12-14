"""Image -> severity probabilities (minor / moderate / severe).

Uses the trained CNN (temperature-calibrated). If no trained model is present the
module returns mode='demonstration' with rule-based output that is labelled as such."""
import time
import numpy as np
import config
from models import model_loader
from utils.image_processing import to_model_input
from utils.features import extract

def _softmax(z):
    z = z - z.max(); e = np.exp(z); return e / e.sum()

def predict_cnn(bgr, name=None):
    name, model = model_loader.load_cnn(name)
    if model is None:
        return predict_demo(bgr)
    x = to_model_input(bgr)[None]
    t = time.time()
    logits = model(x, training=False).numpy()[0]
    ms = (time.time() - t) * 1000
    T = model_loader.temperature(name)
    p = _softmax(logits / T)
    return dict(mode="trained", model=name, probs={c: float(p[i]) for i, c in enumerate(config.SEVERITY_LABELS)},
                logits=logits.tolist(), temperature=T, latency_ms=ms)

def predict_baseline(bgr, name="logreg"):
    m = model_loader.load_baseline(name)
    if m is None:
        return predict_demo(bgr)
    t = time.time(); f = extract(bgr); p = m.predict_proba(f[None])[0]
    return dict(mode="trained", model=f"baseline_{name}",
                probs={c: float(p[i]) for i, c in enumerate(config.SEVERITY_LABELS)},
                latency_ms=(time.time() - t) * 1000, features=f.tolist())

def predict_demo(bgr):
    """Rule-based placeholder used ONLY when no trained model exists. Clearly labelled."""
    f = extract(bgr); e = float(f[19])  # edge density
    s = np.clip((e - 0.05) / 0.15, 0, 1)
    p = np.array([1 - s, 1 - abs(s - .5) * 2, s]) + 0.2; p /= p.sum()
    return dict(mode="demonstration", model="rule-based simulation (no trained model loaded)",
                probs={c: float(p[i]) for i, c in enumerate(config.SEVERITY_LABELS)}, latency_ms=0.0)

def summarise(probs: dict):
    label = max(probs, key=probs.get)
    score = probs["moderate"] + 2 * probs["severe"]      # expected severity on the 0-2 ordinal scale
    return label, float(probs[label]), float(score)
