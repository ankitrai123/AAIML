"""Split the saved severity CNN into (preprocess, conv-feature model, head) for gradient methods."""
import tensorflow as tf

_cache = {}
def parts(model):
    key = id(model)
    if key in _cache:
        return _cache[key]
    prep = next(l for l in model.layers if l.__class__.__name__ == "PreprocessLayer")
    base = next(l for l in model.layers if isinstance(l, tf.keras.Model))
    head = model.get_layer("severity_logits")
    conv = None
    for l in reversed(base.layers):
        try:
            shp = l.output.shape
        except Exception:
            continue
        if len(shp) == 4 and shp[1] is not None and shp[1] > 1:
            conv = l; break
    feat_model = tf.keras.Model(base.inputs, [conv.output, base.output])
    _cache[key] = (prep, feat_model, head, conv.name)
    return _cache[key]
