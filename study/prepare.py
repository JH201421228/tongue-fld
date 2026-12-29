"""Audit the released CSV/images and generate repeatable, grouped nested folds."""

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


RAW_SHA = "49bd8875bd39b08b59445a88fd2e685c34265c5279b7320bd4a596e79aabdd19"
BASE_SEED = 2026120801
REPEATS = 10


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def audit_images(paths):
    parent = list(range(len(paths)))
    seen = {}
    signatures = []
    thumbs = []
    byte_index = hashlib.sha256()
    exact_pairs = near_pairs = 0

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, path in enumerate(paths):
        byte_index.update(f"{path.name} {digest(path)}\n".encode())
        with Image.open(path) as source:
            image = source.convert("RGB")
            pixel_hash = hashlib.sha256(str(image.size).encode() + image.tobytes()).digest()
            small = np.asarray(image.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
            signature = int.from_bytes(np.packbits(small[:, 1:] > small[:, :-1]).tobytes(), "big")
            thumb = np.asarray(image.resize((16, 16), Image.Resampling.LANCZOS), dtype=np.float32)
        if pixel_hash in seen:
            parent[root(i)] = root(seen[pixel_hash])
            exact_pairs += 1
        for j, previous in enumerate(signatures):
            if (previous ^ signature).bit_count() <= 2 and np.mean((thumb - thumbs[j]) ** 2) <= 9:
                if root(i) != root(j):
                    parent[root(i)] = root(j)
                    near_pairs += 1
        seen[pixel_hash] = i
        signatures.append(signature)
        thumbs.append(thumb)
    return np.array([root(i) for i in range(len(paths))]), exact_pairs, near_pairs, byte_index.hexdigest()


def partition(y, groups, k, seed):
    if len(set(groups)) == len(y):
        splits = StratifiedKFold(k, shuffle=True, random_state=seed).split(y, y)
    else:
        splits = StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(y, y, groups)
    folds = np.full(len(y), -1, dtype=np.int8)
    for fold, (train, test) in enumerate(splits):
        if set(groups[train]) & set(groups[test]) or len(set(y[test])) != 2 or np.any(folds[test] != -1):
            raise ValueError("Invalid class coverage, group overlap or repeated test membership")
        folds[test] = fold
    if np.any(folds < 0):
        raise ValueError("Unassigned records")
    return folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    csv_bytes = args.csv.read_bytes()
    if hashlib.sha256(csv_bytes.replace(b"\r\n", b"\n")).hexdigest() != RAW_SHA:
        raise ValueError("Released CSV fingerprint differs")
    with args.csv.open(encoding="utf-8-sig", newline="") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: row["quesid"])
    ids = [row["quesid"] for row in rows]
    images = {p.name for p in args.images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}
    if len(ids) != 5717 or len(set(ids)) != len(ids) or set(ids) != images:
        raise ValueError("Participant-to-image mapping differs from the release")
    y = np.array([{"_0": 0, "_1": 1}[r["FLD"]] for r in rows], dtype=np.int8)
    groups, exact, near, image_hash = audit_images([args.images / name for name in ids])
    outer = np.empty((REPEATS, len(y)), np.int8)
    inner = np.full((REPEATS, 5, len(y)), -1, np.int8)
    for repeat in range(REPEATS):
        seed = BASE_SEED + repeat * 100
        outer[repeat] = partition(y, groups, 5, seed)
        for fold in range(5):
            train = outer[repeat] != fold
            inner[repeat, fold, train] = partition(y[train], groups[train], 3, seed + 1 + fold)
    summary = {
        "n": len(y), "positive": int(y.sum()), "negative": int((1-y).sum()),
        "csv_lf_sha256": RAW_SHA, "csv_file_sha256": digest(args.csv), "image_inventory_sha256": image_hash,
        "exact_duplicate_records": exact, "additional_near_duplicate_group_merges": near,
        "groups": len(set(groups)), "largest_group": max(Counter(groups).values()),
        "mixed_label_groups": sum(len(set(y[groups == g])) > 1 for g in set(groups)),
        "outer_sha256": hashlib.sha256(outer.tobytes()).hexdigest(),
        "inner_sha256": hashlib.sha256(inner.tobytes()).hexdigest(),
        "repetitions": REPEATS, "outer_folds": 5, "inner_folds": 3,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        stage = Path(temp) / "cohort"
        stage.mkdir()
        np.savez_compressed(stage / "folds.npz", ids=ids, y=y, groups=groups, outer=outer, inner=inner)
        (stage / "audit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        os.rename(stage, args.output)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
