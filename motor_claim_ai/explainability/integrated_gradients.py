"""Integrated Gradients (Sundararajan et al. 2017) for the TensorFlow CNN.

Captum is PyTorch-only; our deployed CNN is Keras/TensorFlow, so IG is implemented
directly (Riemann sum of gradients along a straight path from a black baseline)."""
import numpy as np
import tensorflow as tf

def integrated_gradients(model, x224: np.ndarray, class_idx: int, steps=64, baseline=None):
    x = tf.convert_to_tensor(x224[None], tf.float32)
    b = tf.zeros_like(x) if baseline is None else tf.convert_to_tensor(baseline[None], tf.float32)
    alphas = tf.reshape(tf.linspace(0.0, 1.0, steps + 1), (-1, 1, 1, 1))
    path = b + alphas * (x - b)
    grads = []
    for i in range(0, steps + 1, 13):
        chunk = path[i:i + 13]
        with tf.GradientTape() as tape:
            tape.watch(chunk)
            out = model(chunk, training=False)[:, class_idx]
        grads.append(tape.gradient(out, chunk))
    g = tf.concat(grads, 0)
    avg = (g[:-1] + g[1:]) / 2.0
    ig = ((x - b) * tf.reduce_mean(avg, 0))[0].numpy()
    attr = ig.sum(-1)
    f_x = float(model(x, training=False)[0, class_idx]); f_b = float(model(b, training=False)[0, class_idx])
    gap = float(attr.sum() - (f_x - f_b))
    return dict(attribution=attr, completeness_gap=gap, relative_gap=abs(gap) / (abs(f_x - f_b) + 1e-9), steps=steps)
