"""Export the trained part of each CNN (the severity head + temperature) as a tiny .npz.

The backbones are frozen ImageNet weights, so the full .keras files (10-110 MB) do not
need to be committed: models/model_loader.py rebuilds backbone + head on first use
(downloading the standard Keras ImageNet weights once)."""
import json, os, sys
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
from common import APP
sys.path.insert(0, str(APP))
import config
from models import model_loader

for name in json.loads((APP / "artifacts" / "metrics_cnn.json").read_text()):
    _, m = model_loader.load_cnn(name)
    W, b = m.get_layer("severity_logits").get_weights()
    np.savez(APP / "artifacts" / f"cnn_head_{name}.npz", W=W, b=b, temperature=model_loader.temperature(name))
    print(name, W.shape)
