import numpy as np
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support, f1_score,
                             cohen_kappa_score, confusion_matrix, log_loss)

def ece(probs, y, bins=10):
    conf = probs.max(1); pred = probs.argmax(1); y = np.asarray(y)
    e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)

def reliability(probs, y, bins=10):
    conf = probs.max(1); pred = probs.argmax(1); y = np.asarray(y)
    edges = np.linspace(0, 1, bins + 1); out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        out.append(dict(bin=f"{lo:.1f}-{hi:.1f}", count=int(m.sum()),
                        confidence=float(conf[m].mean()) if m.any() else None,
                        accuracy=float((pred[m] == y[m]).mean()) if m.any() else None))
    return out

def coverage_curve(probs, y, steps=21):
    conf = probs.max(1); correct = probs.argmax(1) == np.asarray(y); out = []
    for t in np.linspace(0.33, 0.99, steps):
        m = conf >= t
        out.append(dict(threshold=round(float(t), 3), coverage=float(m.mean()),
                        accuracy=float(correct[m].mean()) if m.any() else None))
    return out

def summary(probs, y):
    y = np.asarray(y); pred = probs.argmax(1)
    p, r, f, _ = precision_recall_fscore_support(y, pred, average="macro", zero_division=0)
    pc, rc, fc, sc = precision_recall_fscore_support(y, pred, zero_division=0)
    return dict(
        accuracy=float(accuracy_score(y, pred)), precision_macro=float(p), recall_macro=float(r),
        f1_macro=float(f), qwk=float(cohen_kappa_score(y, pred, weights="quadratic")),
        log_loss=float(log_loss(y, np.clip(probs, 1e-7, 1), labels=[0, 1, 2])),
        ece=ece(probs, y), confusion_matrix=confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(),
        per_class={c: dict(precision=float(pc[i]), recall=float(rc[i]), f1=float(fc[i]), support=int(sc[i]))
                   for i, c in enumerate(["minor", "moderate", "severe"])},
        n=int(len(y)))
