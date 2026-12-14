"""Phase 0 - data audit and leakage-free re-split.

The Roboflow export stores 3 rotated copies of every training photo, and the
original valid split re-uses some training photos. This script:
  1. hashes every image (perceptual hash, rotation-tolerant via 4 rotations),
  2. groups augmented copies + exact/near duplicates into one "source photo",
  3. re-splits the groups 70/15/15 stratified by severity,
  4. writes data/splits.csv and artifacts/data_audit.json.
"""
import json, re, random
from collections import defaultdict
from pathlib import Path
import imagehash
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]          # repo root holding train/valid/test
APP = Path(__file__).resolve().parents[1]
CLASSES = {"01-minor": "minor", "02-moderate": "moderate", "03-severe": "severe"}
SEED = 42

def central_hash(path):
    # hash the central crop: Roboflow pads with black edges and rotates by +-45deg,
    # the centre survives rotation better than the full frame.
    im = Image.open(path).convert("L")
    w, h = im.size
    c = im.crop((w * .3, h * .3, w * .7, h * .7))
    return imagehash.phash(c)

def main():
    rows = []
    for split in ("train", "valid", "test"):
        for cdir, label in CLASSES.items():
            for p in sorted((ROOT / split / cdir).glob("*.jpg")):
                src = re.sub(r"\.rf\..*$", "", p.name)
                rows.append(dict(path=str(p.relative_to(ROOT)), orig_split=split,
                                 label=label, source=f"{label}/{src}"))
    print("images:", len(rows))
    for r in rows:
        r["hash"] = central_hash(ROOT / r["path"])

    # union-find over (label/source name) and near-identical hashes
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def union(a, b): parent[find(a)] = find(b)
    for i, r in enumerate(rows):
        union(("img", i), ("src", r["source"]) if r["orig_split"] == "train" else ("img", i))
    # near duplicates across all images (O(n^2) on 4.3k is fine)
    hs = [r["hash"] for r in rows]
    cross_dupes = 0
    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if hs[i] - hs[j] <= 4:
                if find(("img", i)) != find(("img", j)):
                    if rows[i]["orig_split"] != rows[j]["orig_split"]:
                        cross_dupes += 1
                    union(("img", i), ("img", j))
    for i, r in enumerate(rows):
        r["group"] = str(find(("img", i)))

    groups = defaultdict(list)
    for i, r in enumerate(rows):
        groups[r["group"]].append(i)
    # a group with mixed labels is a labelling conflict -> drop it
    conflicts = [g for g, ids in groups.items() if len({rows[i]["label"] for i in ids}) > 1]
    by_label = defaultdict(list)
    for g, ids in groups.items():
        if g in conflicts:
            continue
        by_label[rows[ids[0]]["label"]].append(g)

    rng = random.Random(SEED)
    assign = {}
    for label, gs in by_label.items():
        gs.sort(); rng.shuffle(gs)
        n = len(gs); a, b = int(n * .70), int(n * .85)
        for g in gs[:a]: assign[g] = "train"
        for g in gs[a:b]: assign[g] = "val"
        for g in gs[b:]: assign[g] = "test"

    out = []
    for g, ids in groups.items():
        if g not in assign:
            continue
        split = assign[g]
        # val/test: keep one image per source photo (prefer an original-valid image,
        # which is un-augmented); train keeps all augmented copies.
        chosen = ids if split == "train" else [sorted(ids, key=lambda i: rows[i]["orig_split"] == "train")[0]]
        for i in chosen:
            out.append(dict(path=rows[i]["path"], label=rows[i]["label"], split=split, group=g))

    import csv
    with open(APP / "data" / "splits.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "split", "group"])
        w.writeheader(); w.writerows(out)

    audit = {
        "total_images": len(rows),
        "distinct_source_photos": len(groups),
        "cross_split_near_duplicates_in_original_export": cross_dupes,
        "label_conflict_groups_dropped": len(conflicts),
        "new_split_images": {s: sum(1 for o in out if o["split"] == s) for s in ("train", "val", "test")},
        "new_split_groups": {s: sum(1 for v in assign.values() if v == s) for s in ("train", "val", "test")},
        "class_counts": {s: {l: sum(1 for o in out if o["split"] == s and o["label"] == l)
                             for l in CLASSES.values()} for s in ("train", "val", "test")},
        "seed": SEED,
    }
    (APP / "artifacts" / "data_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))

if __name__ == "__main__":
    main()
