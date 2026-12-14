"""Hand-crafted image features for the Model A baseline (paper section 5.1).

Colour statistics (HSV mean / spread / histograms), edge statistics (edge density,
gradient strength, edge-direction histogram), a pooled HOG summary and an LBP
texture histogram. Every feature has a readable name so SHAP / LIME / permutation
importance can be shown to a non-technical audience.
"""
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern

SIZE = 256
HBINS, SBINS, VBINS, DBINS, LBINS = 8, 4, 4, 8, 10

def _names():
    n = []
    for ch in ("hue", "saturation", "brightness"):
        n += [f"{ch}_mean", f"{ch}_std"]
    n += [f"hue_hist_{i}" for i in range(HBINS)]
    n += [f"sat_hist_{i}" for i in range(SBINS)]
    n += [f"bright_hist_{i}" for i in range(VBINS)]
    n += ["edge_density", "grad_mean", "grad_std", "grad_p90"]
    n += [f"edge_dir_{i*180//DBINS}deg" for i in range(DBINS)]
    n += ["hog_mean", "hog_std", "hog_max_mean"]
    n += [f"lbp_texture_{i}" for i in range(LBINS)]
    n += ["dark_pixel_share", "glare_pixel_share", "colourfulness"]
    return n

FEATURE_NAMES = _names()

def extract(img_bgr: np.ndarray) -> np.ndarray:
    img = cv2.resize(img_bgr, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # ignore the black padding Roboflow adds (letterbox + rotation corners)
    mask = gray > 8
    if mask.sum() < 100:
        mask[:] = True
    f = []
    h, s, v = hsv[..., 0][mask] / 180, hsv[..., 1][mask] / 255, hsv[..., 2][mask] / 255
    for ch in (h, s, v):
        f += [ch.mean(), ch.std()]
    f += list(np.histogram(h, HBINS, (0, 1))[0] / len(h))
    f += list(np.histogram(s, SBINS, (0, 1))[0] / len(s))
    f += list(np.histogram(v, VBINS, (0, 1))[0] / len(v))
    edges = cv2.Canny(gray, 80, 160) > 0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0); gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    mag = np.hypot(gx, gy)[mask] / 1442.0
    f += [edges[mask].mean(), mag.mean(), mag.std(), np.percentile(mag, 90)]
    ang = (np.degrees(np.arctan2(gy, gx)) % 180)[edges & mask]
    dh = np.histogram(ang, DBINS, (0, 180))[0]
    f += list(dh / max(dh.sum(), 1))
    hg = hog(cv2.resize(gray, (128, 128)), orientations=9, pixels_per_cell=(16, 16),
             cells_per_block=(2, 2), feature_vector=False)
    f += [hg.mean(), hg.std(), hg.max(axis=-1).mean()]
    lbp = local_binary_pattern(gray, 8, 1, "uniform")[mask]
    f += list(np.histogram(lbp, LBINS, (0, LBINS))[0] / len(lbp))
    b, g, r = [img[..., i][mask].astype(np.float32) for i in range(3)]
    rg, yb = r - g, 0.5 * (r + g) - b
    f += [(gray[mask] < 40).mean(), (gray[mask] > 245).mean(),
          (np.sqrt(rg.std()**2 + yb.std()**2) + 0.3 * np.sqrt(rg.mean()**2 + yb.mean()**2)) / 255]
    return np.asarray(f, dtype=np.float32)

def extract_path(path) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"cannot read {path}")
    return extract(img)
