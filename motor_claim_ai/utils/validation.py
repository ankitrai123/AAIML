"""Step 2 of the paper's pipeline: photo quality and authenticity checks.

Implemented: file type/size, resolution, blur (variance of Laplacian), under-exposure,
glare, and re-used photo detection (perceptual hash against a reference library of
previously submitted photos - here the training split stands in for past claims).
Not implemented (stated honestly in the UI): screen-photo (moiré) and AI-edit detection.
"""
import json
import cv2
import numpy as np
import imagehash
from PIL import Image
import config

_index = None
def _hash_index():
    global _index
    if _index is None:
        p = config.ARTIFACTS / "phash_index.json"
        _index = [(imagehash.hex_to_hash(h), ref) for h, ref in json.loads(p.read_text(encoding="utf-8"))] if p.exists() else []
    return _index

def phash(bgr):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    im = Image.fromarray(rgb).convert("L"); w, h = im.size
    return imagehash.phash(im.crop((w * .3, h * .3, w * .7, h * .7)))

def check_file(filename: str, nbytes: int):
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in {"jpg", "jpeg", "png", "webp", "bmp"}:
        return f"Unsupported file type '.{ext}'. Please upload JPG, PNG or WEBP."
    if nbytes > config.QUALITY["max_bytes"]:
        return "File is larger than 10 MB."
    return None

def quality(bgr: np.ndarray, session_hashes=None) -> dict:
    q = config.QUALITY
    h, w = bgr.shape[:2]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    valid = gray > 8                       # ignore letterbox padding
    g = gray[valid] if valid.sum() > 100 else gray.ravel()
    small = cv2.resize(gray, (512, int(512 * h / w)) if w > 512 else (w, h))
    blur = float(cv2.Laplacian(small, cv2.CV_64F).var())
    dark = float((g < 45).mean()); glare = float((g > 248).mean())
    checks = [
        dict(name="Resolution", ok=min(h, w) >= q["min_side"], value=f"{w}×{h}px",
             detail=f"Minimum side {q['min_side']}px"),
        dict(name="Sharpness", ok=blur >= q["blur_var_min"], value=f"{blur:.0f}",
             detail=f"Laplacian variance ≥ {q['blur_var_min']:.0f} (lower = blurrier)"),
        dict(name="Exposure", ok=dark <= q["dark_max"], value=f"{dark:.0%} dark",
             detail="Too many very dark pixels suggests night/under-exposure"),
        dict(name="Glare", ok=glare <= q["glare_max"], value=f"{glare:.0%} blown-out",
             detail="Reflections/glare hide damage detail"),
    ]
    ph = phash(bgr); dup = None
    for ref_h, ref in _hash_index():
        if ph - ref_h <= q["dup_hamming"]:
            dup = ref; break
    session_dup = any(ph - s <= q["dup_hamming"] for s in (session_hashes or []))
    checks.append(dict(name="Re-used photo", ok=dup is None and not session_dup,
                       value="match found" if (dup or session_dup) else "no match",
                       detail="Perceptual-hash match against previously submitted claim photos"
                              + (" (duplicate within this claim)" if session_dup else "")))
    soft = sum(1 for c in checks[:4] if not c["ok"])
    score = float(np.clip(1 - 0.22 * soft - (0.4 if blur < q["blur_var_min"] / 2 else 0), 0, 1))
    return dict(checks=checks, passed=all(c["ok"] for c in checks), quality_score=round(score, 2),
                authenticity_flag=bool(dup or session_dup), phash=str(ph),
                not_checked=["Photo-of-a-screen (moiré) detection", "AI-generated / edited image detection"])
