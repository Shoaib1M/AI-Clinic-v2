"""Convert the raw DDXPlus CSVs into compact NumPy arrays.

    python -m training.prepare_data            # all splits
    python -m training.prepare_data --limit 5000   # quick smoke run

Output (data/processed/<split>.npz):
    X        uint8 (N, F)  evidence features, value x10 (binary 1 -> 10, scale 6 -> 6)
    y        int16 (N,)    condition index
    age      uint8 (N,)
    male     uint8 (N,)
    initial  int16 (N,)    index into kb.parent_groups of the chief complaint (INITIAL_EVIDENCE);
                           load_split converts it to a kb.groups index
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import numpy as np

from app.ml.kb import KnowledgeBase

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
ARTIFACTS = ROOT / "backend" / "artifacts"

SPLITS = {"train": "release_train_patients", "validate": "release_validate_patients",
          "test": "release_test_patients"}


def convert(kb: KnowledgeBase, path: Path, limit: int | None = None) -> dict[str, np.ndarray]:
    with path.open(encoding="utf-8") as fh:
        n = sum(1 for _ in fh) - 1
    if limit:
        n = min(n, limit)
    X = np.zeros((n, kb.n_features), dtype=np.uint8)
    y = np.zeros(n, dtype=np.int16)
    age = np.zeros(n, dtype=np.uint8)
    male = np.zeros(n, dtype=np.uint8)
    initial = np.zeros(n, dtype=np.int16)
    name_to_idx = {c.name: c.index for c in kb.conditions}
    cache: dict[str, list[tuple[int, float]]] = {}
    parent_index = {g: i for i, g in enumerate(kb.parent_groups)}

    with path.open(encoding="utf-8") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            if i >= n:
                break
            for tok in json.loads(row["EVIDENCES"].replace("'", '"')):
                feats = cache.get(tok)
                if feats is None:
                    feats = cache[tok] = kb.token_features(tok)
                for idx, val in feats:
                    X[i, idx] = max(X[i, idx], int(round(val * 10)))
            y[i] = name_to_idx[row["PATHOLOGY"]]
            age[i] = min(int(row["AGE"]), 255)
            male[i] = row["SEX"].upper() == "M"
            initial[i] = parent_index[kb.group_name_of(row["INITIAL_EVIDENCE"])]
    return {"X": X, "y": y, "age": age, "male": male, "initial": initial}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--splits", nargs="*", default=list(SPLITS))
    args = ap.parse_args()

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    for f in ("release_evidences.json", "release_conditions.json"):
        shutil.copy(RAW / f, ARTIFACTS / f)
    kb = KnowledgeBase.from_files(ARTIFACTS / "release_evidences.json", ARTIFACTS / "release_conditions.json")
    print(f"{kb.n_features} features, {kb.n_groups} question groups, {kb.n_classes} conditions")

    OUT.mkdir(parents=True, exist_ok=True)
    for split in args.splits:
        t = time.time()
        arrays = convert(kb, RAW / SPLITS[split], args.limit)
        np.savez_compressed(OUT / f"{split}.npz", **arrays)
        print(f"{split}: {len(arrays['y']):,} patients in {time.time() - t:.0f}s")


if __name__ == "__main__":
    main()
