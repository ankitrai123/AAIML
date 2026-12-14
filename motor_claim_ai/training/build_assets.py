"""Perceptual-hash library of past claim photos (train split) + sample photos (test split)."""
import json, shutil, sys
import cv2
from common import APP, ROOT, load_splits
sys.path.insert(0, str(APP))
from utils.validation import phash

sp = load_splits()
idx = []
for r in sp["train"]:
    idx.append([str(phash(cv2.imread(str(ROOT / r["path"])))), r["path"]])
(APP / "artifacts" / "phash_index.json").write_text(json.dumps(idx))
out = APP / "static" / "images" / "samples"; out.mkdir(parents=True, exist_ok=True)
picked = {"minor": [], "moderate": [], "severe": []}
for r in sp["test"]:
    if len(picked[r["label"]]) < 4 and "valid" in r["path"]:
        picked[r["label"]].append(r)
meta = []
for lab, rows in picked.items():
    for i, r in enumerate(rows):
        im = cv2.imread(str(ROOT / r["path"]))
        im = cv2.resize(im, (480, 480), interpolation=cv2.INTER_AREA)
        name = f"{lab}_{i+1}.jpg"; cv2.imwrite(str(out / name), im, [cv2.IMWRITE_JPEG_QUALITY, 88])
        meta.append(dict(file=name, label=lab, source=r["path"]))
(APP / "data" / "samples.json").write_text(json.dumps(meta, indent=1))
print(len(idx), "hashes;", len(meta), "samples")
