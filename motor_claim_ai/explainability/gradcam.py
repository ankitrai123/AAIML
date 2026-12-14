"""Grad-CAM (Selvaraju et al. 2017) - MODEL-SPECIFIC: needs a CNN with spatial conv features.

Shows which regions of the last convolutional feature map most increased the logit of
the selected class. It is an attention visualisation, not proof of the model's reasoning."""
import numpy as np
import tensorflow as tf
import cv2
from explainability._cnn_parts import parts

def gradcam(model, x224: np.ndarray, class_idx=None):
    prep, feat_model, head, layer = parts(model)
    conv, _ = feat_model(prep(tf.convert_to_tensor(x224[None])), training=False)
    with tf.GradientTape() as tape:
        tape.watch(conv)
        # the backbones end in global average pooling, so logits = head(mean(conv))
        logits = head(tf.reduce_mean(conv, axis=(1, 2)))
        if class_idx is None:
            class_idx = int(tf.argmax(logits[0]))
        target = logits[:, class_idx]
    g = tape.gradient(target, conv)[0].numpy()
    a = conv[0].numpy()
    w = g.mean(axis=(0, 1))                      # channel importance = pooled gradients
    cam = np.maximum((a * w).sum(-1), 0)         # ReLU: keep evidence FOR the class
    cam = cv2.resize(cam, (x224.shape[1], x224.shape[0]), interpolation=cv2.INTER_CUBIC)
    cam = cam / cam.max() if cam.max() > 0 else cam
    return dict(heatmap=cam, class_idx=class_idx, layer=layer)
