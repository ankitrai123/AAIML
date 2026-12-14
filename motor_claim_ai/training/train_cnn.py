"""Model B: transfer learning with ImageNet-pretrained Keras backbones.

For each backbone we extract frozen global-average-pooled embeddings (with a
horizontal-flip copy of every training image as augmentation), fit a
multinomial logistic head, then transplant the head into a Keras Dense layer so
the deployed model is a single differentiable network (needed for Grad-CAM and
Integrated Gradients). Temperature scaling is fitted on the validation split.
"""
import json, time, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from scipy.optimize import minimize_scalar
from common import APP, ROOT, load_splits, y_of
import metrics

K = tf.keras
BACKBONES = {
    "mobilenet_v2": (K.applications.MobileNetV2, K.applications.mobilenet_v2.preprocess_input),
    "efficientnet_b0": (K.applications.EfficientNetB0, K.applications.efficientnet.preprocess_input),
    "resnet50": (K.applications.ResNet50, K.applications.resnet50.preprocess_input),
    "convnext_tiny": (K.applications.ConvNeXtTiny, K.applications.convnext.preprocess_input),
}
SIZE = 224

def load(rows, flip=False):
    out = []
    for r in rows:
        im = tf.io.decode_jpeg(tf.io.read_file(str(ROOT / r["path"])), channels=3)
        im = tf.image.resize(im, (SIZE, SIZE))
        out.append(tf.image.flip_left_right(im) if flip else im)
    return np.stack([o.numpy() for o in out]).astype(np.float32)

def fit_temperature(logits, y):
    def nll(t):
        z = logits / t; z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -lp[np.arange(len(y)), y].mean()
    return float(minimize_scalar(nll, bounds=(0.05, 10), method="bounded").x)

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def main():
    sp = load_splits(); Y = {s: np.array(y_of(sp[s])) for s in sp}
    imgs = {s: load(sp[s]) for s in sp}
    imgs["train_flip"] = load(sp["train"], flip=True)
    mpath = APP / "artifacts" / "metrics_cnn.json"
    results = json.loads(mpath.read_text()) if mpath.exists() else {}
    wanted = sys.argv[1:] or list(BACKBONES)          # e.g. python train_cnn.py convnext_tiny
    for name, (ctor, prep) in BACKBONES.items():
        if name not in wanted:
            continue
        t0 = time.time()
        base = ctor(include_top=False, weights="imagenet", input_shape=(SIZE, SIZE, 3), pooling="avg")
        emb = {}
        for s in imgs:   # in chunks to bound memory (preprocess_input may copy)
            emb[s] = np.concatenate([base.predict(prep(imgs[s][i:i + 256].copy()), batch_size=32, verbose=0)
                                     for i in range(0, len(imgs[s]), 256)])
        Xtr = np.concatenate([emb["train"], emb["train_flip"]]); ytr = np.concatenate([Y["train"], Y["train"]])
        best = None
        for C in (0.01, 0.03, 0.1, 0.3, 1.0):
            clf = LogisticRegression(C=C, max_iter=4000).fit(Xtr, ytr)
            f1 = metrics.summary(clf.predict_proba(emb["val"]), Y["val"])["f1_macro"]
            if best is None or f1 > best[0]:
                best = (f1, C, clf)
        _, C, clf = best
        logits_val = emb["val"] @ clf.coef_.T + clf.intercept_
        T = fit_temperature(logits_val, Y["val"])
        logits_test = emb["test"] @ clf.coef_.T + clf.intercept_
        p_raw, p_cal = softmax(logits_test), softmax(logits_test / T)
        # build the deployable single network: preprocessing + backbone + dense head (+T)
        inp = K.Input((SIZE, SIZE, 3), name="image")
        feat = base(prep_layer(name)(inp))
        dense = K.layers.Dense(3, name="severity_logits")
        logits = dense(feat)
        model = K.Model(inp, logits, name=f"severity_{name}")
        dense.set_weights([clf.coef_.T.astype(np.float32), clf.intercept_.astype(np.float32)])
        # timing: single-image latency on CPU
        one = imgs["test"][:1]
        model.predict(one, verbose=0)
        t = time.time()
        for _ in range(10): model(one, training=False)
        ms = (time.time() - t) / 10 * 1000
        path = APP / "artifacts" / f"cnn_{name}.keras"
        model.save(path)
        out = dict(val=metrics.summary(softmax(logits_val / T), Y["val"]),
                   test=metrics.summary(p_cal, Y["test"]),
                   test_uncalibrated=dict(ece=metrics.ece(p_raw, Y["test"]),
                                          log_loss=metrics.summary(p_raw, Y["test"])["log_loss"]),
                   reliability_test=metrics.reliability(p_cal, Y["test"]),
                   coverage_test=metrics.coverage_curve(p_cal, Y["test"]),
                   temperature=T, head_C=C, params=int(model.count_params()),
                   model_size_mb=path.stat().st_size / 1e6, inference_ms_per_image=ms,
                   train_seconds=time.time() - t0)
        np.save(APP / "artifacts" / f"probs_test_cnn_{name}.npy", p_cal)
        results[name] = out
        print(name, "val f1", round(out["val"]["f1_macro"], 3), "test f1", round(out["test"]["f1_macro"], 3),
              "qwk", round(out["test"]["qwk"], 3), "ece", round(out["test"]["ece"], 3),
              f"{ms:.0f}ms", f"T={T:.2f}", flush=True)
        json.dump(results, open(mpath, "w"), indent=2)

def prep_layer(name):
    from models.preprocess_layers import PreprocessLayer
    return PreprocessLayer(kind=name)

if __name__ == "__main__":
    main()
