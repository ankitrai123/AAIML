"""SHAP explanations.

Routing models (structured claim features):
  TreeExplainer   - XGBoost, Random Forest  (exact, model-specific, fast)
  LinearExplainer - Logistic Regression     (model-specific, closed form; on standardised inputs)
  KernelExplainer - any model               (model-agnostic, sampled approximation, slow)
Image models:
  Partition explainer with an image blur masker (region-level Shapley values, model-agnostic)
  GradientExplainer (expected gradients) for the CNN - the SHAP-family deep-model explainer that
  works with Keras 3; shap.DeepExplainer does not support Keras 3 / TF 2.16+ models.
Values are in the model's raw output space: log-odds (LR, XGBoost) or probability (RF).
"""
import functools
import numpy as np
import pandas as pd
import shap
import config
from models import claim_routing
from models.claim_routing import FEATURES, LABELS, to_matrix

@functools.lru_cache(maxsize=1)
def claims():
    return pd.read_csv(config.DATA / "sample_claims.csv")

@functools.lru_cache(maxsize=1)
def split():
    return np.load(config.ARTIFACTS / "routing_split.npz")

def _background(n=100):
    X = to_matrix(claims()); tr = split()["train"]
    rng = np.random.default_rng(0)
    return X[rng.choice(tr, n, replace=False)]

def output_space(model_name):
    return "probability" if model_name == "random_forest" else "log-odds"

@functools.lru_cache(maxsize=8)
def explainer(model_name, method):
    m = claim_routing.load(model_name)
    if method == "tree":
        if model_name not in ("xgboost", "random_forest"):
            raise ValueError("TreeSHAP needs a tree-based model (XGBoost or Random Forest).")
        return shap.TreeExplainer(m)
    if method == "linear":
        if model_name != "logreg":
            raise ValueError("LinearExplainer needs a linear model (Logistic Regression).")
        scaler, lr = m.steps[0][1], m.steps[-1][1]
        return shap.LinearExplainer(lr, scaler.transform(_background(300)))
    if method == "kernel":
        bg = shap.kmeans(_background(400), 20)
        return shap.KernelExplainer(m.predict_proba, bg)
    raise ValueError(method)

def _values(model_name, method, X, nsamples=300):
    ex = explainer(model_name, method)
    if method == "linear":
        X = claim_routing.load(model_name).steps[0][1].transform(X)
    sv = ex.shap_values(X, nsamples=nsamples) if method == "kernel" else ex.shap_values(X)
    sv = np.asarray(sv)
    if sv.ndim == 3 and sv.shape[0] == len(config.TRACKS) and sv.shape[-1] != len(config.TRACKS):
        sv = np.transpose(sv, (1, 2, 0))           # -> (n, features, classes)
    base = np.atleast_1d(ex.expected_value)
    return sv, base

def default_method(model_name):
    return {"xgboost": "tree", "random_forest": "tree", "logreg": "linear"}[model_name]

def local(claim: dict, model_name="xgboost", method=None, class_name=None):
    method = method or default_method(model_name)
    df = claim_routing.from_dict(claim); X = to_matrix(df)
    sv, base = _values(model_name, method, X)
    probs = claim_routing.predict_proba(claim, model_name)
    cls = class_name or max(probs, key=probs.get); k = config.TRACKS.index(cls)
    vals = sv[0, :, k]; raw = X[0]
    items = [dict(feature=f, label=LABELS[f], value=float(raw[i]), shap=float(vals[i]))
             for i, f in enumerate(FEATURES)]
    items.sort(key=lambda d: -abs(d["shap"]))
    return dict(model=model_name, method=method, explainer=type(explainer(model_name, method)).__name__,
                output_space=output_space(model_name) if method != "kernel" else "probability",
                class_name=cls, base_value=float(base[k]), prediction_raw=float(base[k] + vals.sum()),
                probabilities=probs, contributions=items)

@functools.lru_cache(maxsize=8)
def global_summary(model_name="xgboost", method=None, n=400):
    method = method or default_method(model_name)
    if method == "kernel":
        n = min(n, 60)
    if model_name == "random_forest":
        n = min(n, 200)        # path-dependent TreeSHAP on 300 deep trees is slower
    te = split()["test"][:n]
    df = claims().iloc[te]; X = to_matrix(df)
    sv, base = _values(model_name, method, X, nsamples=150)
    out = dict(model=model_name, method=method, n=int(len(te)), features=FEATURES,
               labels=[LABELS[f] for f in FEATURES], classes={})
    for k, c in enumerate(config.TRACKS):
        s = sv[:, :, k]
        mean_abs = np.abs(s).mean(0)
        order = np.argsort(-mean_abs)
        bees = []
        for j in order[:10]:
            col = X[:, j]; lo, hi = np.percentile(col, 2), np.percentile(col, 98)
            norm = np.clip((col - lo) / (hi - lo + 1e-9), 0, 1)
            bees.append(dict(feature=FEATURES[j], label=LABELS[FEATURES[j]],
                             points=[[float(s[i, j]), float(norm[i])] for i in range(0, len(te), 2)]))
        out["classes"][c] = dict(
            base_value=float(base[k]),
            importance=[dict(feature=FEATURES[j], label=LABELS[FEATURES[j]], mean_abs=float(mean_abs[j]))
                        for j in order],
            beeswarm=bees)
    out["_X"] = X; out["_sv"] = sv
    return out

def dependence(feature, class_name="assessor", model_name="xgboost", color_by=None):
    g = global_summary(model_name)
    j = FEATURES.index(feature); k = config.TRACKS.index(class_name)
    X, sv = g["_X"], g["_sv"]
    if color_by is None:   # pick the feature whose values best explain residual SHAP (interaction proxy)
        resid = sv[:, j, k]
        cors = [abs(np.corrcoef(X[:, i], resid)[0, 1]) if i != j and X[:, i].std() > 0 else 0
                for i in range(len(FEATURES))]
        color_by = FEATURES[int(np.nanargmax(cors))]
    c = FEATURES.index(color_by)
    return dict(feature=feature, label=LABELS[feature], color_by=color_by, color_label=LABELS[color_by],
                class_name=class_name,
                points=[[float(X[i, j]), float(sv[i, j, k]), float(X[i, c])] for i in range(len(X))])

# ---------------- image SHAP ----------------
def image_partition(model, x224, class_idx, max_evals=300):
    """Region-level Shapley values via shap's Partition explainer + blur masker."""
    from scipy.special import softmax
    def f(batch):
        return softmax(model.predict(np.asarray(batch, np.float32), batch_size=50, verbose=0), axis=1)
    masker = shap.maskers.Image("blur(32,32)", x224.shape)
    ex = shap.Explainer(f, masker, output_names=config.SEVERITY_LABELS)
    sv = ex(x224[None], max_evals=max_evals, batch_size=50, outputs=[class_idx])
    vals = np.asarray(sv.values)[0, ..., 0].sum(-1)
    return dict(attribution=vals, max_evals=max_evals, total=float(vals.sum()))

def image_gradient(model, x224, class_idx, background=None, nsamples=40):
    """Expected-gradients SHAP (shap.GradientExplainer) on the CNN logits."""
    import tensorflow as tf
    if background is None:
        rng = np.random.default_rng(0)
        background = np.stack([np.zeros_like(x224), np.full_like(x224, 127.5),
                               rng.uniform(0, 255, x224.shape).astype(np.float32)])
    ex = shap.GradientExplainer(model, background)
    sv = ex.shap_values(x224[None], nsamples=nsamples, ranked_outputs=None)
    sv = np.asarray(sv)
    if sv.ndim == 5:          # (1, H, W, C, classes)
        vals = sv[0, ..., class_idx].sum(-1)
    else:                     # list per class
        vals = sv[class_idx][0].sum(-1)
    return dict(attribution=vals, nsamples=nsamples)

def baseline_image_linear(features: np.ndarray, class_idx: int):
    """LinearExplainer on the hand-crafted-feature logistic regression image baseline."""
    from models import model_loader
    from utils.features import FEATURE_NAMES
    m = model_loader.load_baseline("logreg")
    scaler, lr = m.steps[0][1], m.steps[-1][1]
    bg = np.load(config.ARTIFACTS / "baseline_features.npz")["X_train"]
    ex = shap.LinearExplainer(lr, scaler.transform(bg[::5]))
    sv = np.asarray(ex.shap_values(scaler.transform(features[None])))
    vals = sv[0, :, class_idx] if sv.shape[-1] == 3 else sv[class_idx][0]
    base = float(np.atleast_1d(ex.expected_value)[class_idx])
    items = sorted([dict(feature=n, label=n.replace("_", " "), value=float(features[i]), shap=float(vals[i]))
                    for i, n in enumerate(FEATURE_NAMES)], key=lambda d: -abs(d["shap"]))
    return dict(base_value=base, contributions=items[:15], output_space="log-odds",
                rest=float(sum(d["shap"] for d in items[15:])))
