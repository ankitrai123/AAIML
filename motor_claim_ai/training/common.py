import csv, sys
from pathlib import Path
APP = Path(__file__).resolve().parents[1]
ROOT = APP.parent
sys.path.insert(0, str(APP))
LABELS = ["minor", "moderate", "severe"]

def load_splits():
    rows = list(csv.DictReader(open(APP / "data" / "splits.csv")))
    out = {s: [r for r in rows if r["split"] == s] for s in ("train", "val", "test")}
    return out

def y_of(rows):
    return [LABELS.index(r["label"]) for r in rows]
