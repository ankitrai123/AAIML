"""Registry of trained models + their evaluation metrics (single source of truth)."""
import json, os, threading, time
import joblib
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import config

_lock = threading.Lock()
_models = {}

def _read(name):
    p = config.ARTIFACTS / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}

def metrics():
    return dict(baseline=_read("metrics_baseline.json"), cnn=_read("metrics_cnn.json"),
                routing=_read("metrics_routing.json"), pipeline=_read("metrics_pipeline.json"),
                audit=_read("data_audit.json"), overrides=_read("metrics_overrides.json"))

def _has_model(k):
    return (config.ARTIFACTS / f"cnn_{k}.keras").exists() or (config.ARTIFACTS / f"cnn_head_{k}.npz").exists()

def available_cnns():
    return [k for k in metrics()["cnn"] if _has_model(k)]

def deployed_cnn_name():
    cnn = metrics()["cnn"]
    if config.DEPLOYED_IMAGE_MODEL != "auto" and config.DEPLOYED_IMAGE_MODEL in cnn:
        return config.DEPLOYED_IMAGE_MODEL
    avail = available_cnns()
    if not avail:
        return None
    return max(avail, key=lambda k: cnn[k]["val"]["f1_macro"])   # select on VALIDATION, not test

def load_cnn(name=None):
    name = name or deployed_cnn_name()
    if name is None:
        return None, None
    with _lock:
        if name not in _models:
            failed = _failed.get(name)
            if failed and time.time() - failed[0] < 300:     # don't retry a slow failing load on every click
                raise failed[1]
            try:
                _models[name] = _load_full(name) or _rebuild(name)
                _failed.pop(name, None)
            except Exception as e:
                _failed[name] = (time.time(), e)
                raise
    return name, _models[name]

_failed = {}

def _load_full(name):
    """The saved trained network (shipped for the deployed model); None if absent or unreadable."""
    full = config.ARTIFACTS / f"cnn_{name}.keras"
    if not full.exists():
        return None
    try:
        import tensorflow as tf
        from models.preprocess_layers import PreprocessLayer  # noqa: registers class
        return tf.keras.models.load_model(full, compile=False, safe_mode=False)
    except Exception:
        import traceback
        print(f" * Could not read {full.name}; rebuilding from the ImageNet backbone + trained head:", flush=True)
        traceback.print_exc()
        return None

BACKBONES = {"mobilenet_v2": "MobileNetV2", "efficientnet_b0": "EfficientNetB0",
             "resnet50": "ResNet50", "convnext_tiny": "ConvNeXtTiny"}

def _rebuild(name):
    """Frozen ImageNet backbone (Keras downloads its weights once) + our trained head."""
    import numpy as np
    import tensorflow as tf
    from models.preprocess_layers import PreprocessLayer
    head = np.load(config.ARTIFACTS / f"cnn_head_{name}.npz")
    K = tf.keras
    try:
        base = getattr(K.applications, BACKBONES[name])(include_top=False, weights="imagenet",
                                                           input_shape=(224, 224, 3), pooling="avg")
    except Exception as e:
        import os
        cache = os.path.join(os.environ.get("KERAS_HOME", os.path.join(os.path.expanduser("~"), ".keras")), "models")
        raise RuntimeError(
            f"Could not load the ImageNet weights for {BACKBONES[name]} ({type(e).__name__}: {e}). "
            f"They are downloaded once (about 100 MB) from storage.googleapis.com on first use. "
            f"Check the internet connection (some campus / office networks block it), delete any "
            f"partly downloaded file in {cache} and restart the app.") from e
    inp = K.Input((224, 224, 3), name="image")
    dense = K.layers.Dense(3, name="severity_logits")
    model = K.Model(inp, dense(base(PreprocessLayer(kind=name)(inp))), name=f"severity_{name}")
    dense.set_weights([head["W"], head["b"]])
    return model

def temperature(name):
    return metrics()["cnn"].get(name, {}).get("temperature", 1.0)

def load_baseline(name="logreg"):
    key = f"baseline_{name}"
    with _lock:
        if key not in _models:
            p = config.ARTIFACTS / f"{key}.pkl"
            _models[key] = joblib.load(p) if p.exists() else None
    return _models[key]
