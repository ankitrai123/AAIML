"""Serializable preprocessing layer so saved .keras models take raw 0-255 RGB."""
import tensorflow as tf

@tf.keras.utils.register_keras_serializable(package="motor_claim_ai")
class PreprocessLayer(tf.keras.layers.Layer):
    def __init__(self, kind="mobilenet_v2", **kw):
        super().__init__(**kw); self.kind = kind
    def call(self, x):
        if self.kind == "mobilenet_v2":
            return x / 127.5 - 1.0
        if self.kind == "resnet50":
            mean = tf.constant([103.939, 116.779, 123.68])
            return x[..., ::-1] - mean
        return x  # efficientnet / convnext include their own normalisation
    def get_config(self):
        return {**super().get_config(), "kind": self.kind}
