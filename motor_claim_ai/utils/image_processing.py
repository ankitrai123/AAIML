"""Image I/O and visualisation helpers."""
import base64, io
import cv2
import numpy as np
from PIL import Image, ImageOps

MODEL_SIZE = 224

def decode(data: bytes) -> np.ndarray:
    """bytes -> BGR uint8, honouring EXIF orientation."""
    im = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)

def to_model_input(bgr: np.ndarray, size=MODEL_SIZE) -> np.ndarray:
    """BGR -> float32 RGB (size, size, 3) in 0-255; letterboxed like the training data."""
    h, w = bgr.shape[:2]; s = max(h, w)
    canvas = np.zeros((s, s, 3), np.uint8)
    canvas[(s - h) // 2:(s - h) // 2 + h, (s - w) // 2:(s - w) // 2 + w] = bgr
    rgb = cv2.cvtColor(cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32)

def png_b64(rgb: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    return "data:image/png;base64," + base64.b64encode(buf).decode()

def jpg_b64(rgb: np.ndarray, q=88) -> str:
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()

def heat_rgb(heat: np.ndarray, colormap=cv2.COLORMAP_JET) -> np.ndarray:
    h = np.uint8(255 * np.clip(heat, 0, 1))
    return cv2.cvtColor(cv2.applyColorMap(h, colormap), cv2.COLOR_BGR2RGB).astype(np.float32)

def overlay(rgb: np.ndarray, heat: np.ndarray, alpha=0.45) -> np.ndarray:
    heat = cv2.resize(heat, (rgb.shape[1], rgb.shape[0]))
    return rgb * (1 - alpha) + heat_rgb(heat) * alpha

def diverging_rgb(attr: np.ndarray) -> np.ndarray:
    """signed attribution -> red (pushes towards class) / blue (pushes away)."""
    m = np.abs(attr).max() or 1.0
    a = attr / m
    out = np.ones(attr.shape + (3,), np.float32) * 255
    pos, neg = np.clip(a, 0, 1), np.clip(-a, 0, 1)
    out[..., 1] -= 255 * (pos + neg) * 0.85
    out[..., 2] -= 255 * pos * 0.85
    out[..., 0] -= 255 * neg * 0.85
    return out

def region_box(heat: np.ndarray, q=0.80):
    """Bounding box around the strongest activation region (normalised 0-1 coords)."""
    if heat.max() <= 0:
        return None
    m = (heat >= np.quantile(heat, q)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[i, :4]; H, W = heat.shape
    return dict(x=x / W, y=y / H, w=w / W, h=h / H)
