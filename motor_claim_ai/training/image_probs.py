"""Image-model severity probabilities used to give synthetic claims REAL image-model
behaviour (train/serve parity).

  train split -> OUT-OF-FOLD predictions (5-fold GroupKFold over source photos, so
                 rotated copies stay in one fold): the head that predicts a photo never
                 saw that photo. Used for routing-model training claims.
  val / test  -> predictions of the deployed model through the live app's pre-processing.
                 Test photos are used only for the offline replay.
Done for the deployed CNN and for the colour/edge logistic-regression baseline."""
import os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import cv2
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.base import clone
from common import APP, ROOT, load_splits, y_of
sys.path.insert(0, str(APP))
from models import model_loader
from utils.image_processing import to_model_input
from explainability._cnn_parts import parts

def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

def main():
    sp = load_splits()
    name, model = model_loader.load_cnn()
    T = model_loader.temperature(name)
    C = model_loader.metrics()["cnn"][name]["head_C"]
    prep, feat_model, head, _ = parts(model)
    feats = np.load(APP / "artifacts" / "baseline_features.npz")
    lr = model_loader.load_baseline("logreg")
    for s in ("val", "test"):
        x = np.stack([to_model_input(cv2.imread(str(ROOT / r["path"]))) for r in sp[s]])
        p = softmax(model.predict(x, batch_size=32, verbose=0) / T)
        np.save(APP / "artifacts" / f"probs_{s}_deployed_cnn.npy", p)
        np.save(APP / "artifacts" / f"probs_{s}_baseline.npy", lr.predict_proba(feats[f"X_{s}"]))
        print(s, name, "accuracy via app pre-processing", round(float((p.argmax(1) == np.array(y_of(sp[s]))).mean()), 3))
    # out-of-fold on train
    rows = sp["train"]; y = np.array(y_of(rows)); groups = np.array([r["group"] for r in rows])
    emb = []
    for i in range(0, len(rows), 128):
        x = np.stack([to_model_input(cv2.imread(str(ROOT / r["path"]))) for r in rows[i:i + 128]])
        emb.append(feat_model.predict(prep(x), batch_size=32, verbose=0)[1])
    emb = np.concatenate(emb)
    oof_cnn = np.zeros((len(rows), 3)); oof_base = np.zeros((len(rows), 3))
    Xb = feats["X_train"]
    for k, (a, b) in enumerate(GroupKFold(5).split(emb, y, groups)):
        h = LogisticRegression(C=C, max_iter=4000).fit(emb[a], y[a])
        oof_cnn[b] = softmax((emb[b] @ h.coef_.T + h.intercept_) / T)
        base = clone(lr).fit(Xb[a], y[a])
        oof_base[b] = base.predict_proba(Xb[b])
    np.save(APP / "artifacts" / "probs_train_deployed_cnn.npy", oof_cnn)
    np.save(APP / "artifacts" / "probs_train_baseline.npy", oof_base)
    print("train OOF accuracy cnn", round(float((oof_cnn.argmax(1) == y).mean()), 3),
          "baseline", round(float((oof_base.argmax(1) == y).mean()), 3))

if __name__ == "__main__":
    main()
