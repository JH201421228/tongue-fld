"""CPU controls for the registered extension. Run from the repository root."""
import csv
import hashlib
import json
import os
import sqlite3
from pathlib import Path

import cv2
import numpy as np
from lightgbm import Booster
from sklearn.metrics import roc_auc_score, brier_score_loss
from threadpoolctl import threadpool_limits

from clinical import clinical_matrix
from descriptors import extract_one
from fit_primary import GRID, select_model
from prepare import partition, digest

OUT = Path("runs/controls")
NAMED = ("original", "grey", "balanced", "dark", "bright")


def save(path, **data):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    os.replace(tmp, path)


def variants(image):
    mask = image.max(2) > 10
    grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    yield cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)
    pixels = image[mask].astype(float)
    means = pixels.mean(0)
    for factor in (means.mean() / np.maximum(means, 1e-6), 0.8, 1.2):
        result = image.copy()
        result[mask] = np.rint(pixels * factor).clip(0, 255).astype(np.uint8)
        yield result


def features(ids, audit, signature):
    path = OUT / "features.npz"
    if not path.exists():
        config = json.loads(Path("study/descriptors.json").read_text())
        inventory = hashlib.sha256()
        arrays = {name: [] for name in NAMED}
        tmp = OUT / "temporary.png"
        try:
            for i, name in enumerate(ids):
                src = Path("private/Tongue_Images") / name
                inventory.update(f"{name} {digest(src)}\n".encode())
                fields, row = extract_one(src, config)
                arrays["original"].append(row)
                for key, img in zip(NAMED[1:], variants(cv2.imread(str(src))), strict=True):
                    if not cv2.imwrite(str(tmp), img, [cv2.IMWRITE_PNG_COMPRESSION, 0]):
                        raise OSError("Failed lossless transform")
                    cols, values = extract_one(tmp, config)
                    if fields != cols or len(values) != 332:
                        raise ValueError("Feature ordering changed")
                    arrays[key].append(values)
                if (i + 1) % 100 == 0:
                    print("features", i + 1, flush=True)
            if inventory.hexdigest() != audit["image_inventory_sha256"]:
                raise ValueError("Image inventory mismatch")
            save(path, signature=signature, ids=ids, **arrays)
        finally:
            tmp.unlink(missing_ok=True)
    with np.load(path) as z:
        if str(z["signature"]) != signature or not np.array_equal(z["ids"], ids):
            raise ValueError("Incompatible feature cache")
        return {key: z[key] for key in NAMED}


def evaluate(name, fold, x, y, test, inner, seed, ids, signature, frozen=None):
    path = OUT / f"{name}-f{fold}.npz"
    if path.exists():
        with np.load(path) as z:
            if (str(z["signature"]) != signature or not np.array_equal(z["ids"], ids[test])
                    or not np.array_equal(z["y"], y[test])):
                raise ValueError("Invalid cached control")
        return
    if frozen:
        model = Booster(model_file=str(frozen))
        pred = model.predict(x[test], num_threads=2)
        meta = {"frozen_model_sha256": digest(frozen)}
        if name == "original":
            with np.load(frozen.with_suffix("").with_suffix(".npz")) as base:
                np.testing.assert_allclose(pred, base["clinical_image"], atol=1e-10, rtol=0)
    else:
        pred, meta, _, _ = select_model(x, y, inner, ~test, test, seed, "tree", GRID)
    meta.update(seed=seed, auc=float(roc_auc_score(y[test], pred)),
                brier=float(brier_score_loss(y[test], pred)),
                split_sha256=hashlib.sha256(test.tobytes() + inner.tobytes()).hexdigest())
    save(path, ids=ids[test], y=y[test], pred=pred, signature=signature, metadata=json.dumps(meta))
    print("complete", name, fold, flush=True)


def main():
    cv2.setNumThreads(1)
    audit = json.loads(Path("reports/cohort-audit.json").read_text())
    source = Path("private/Physiological_Indicators_and_Labels.csv")
    if hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != audit["csv_lf_sha256"]:
        raise ValueError("CSV changed")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: row["quesid"])
    with np.load("private/cohort/folds.npz") as z:
        ids, y, groups, outer, inner = (z[k] for k in ("ids", "y", "groups", "outer", "inner"))
    for key, values in (("inner", inner), ("outer", outer)):
        if hashlib.sha256(values.tobytes()).hexdigest() != audit[key + "_sha256"]:
            raise ValueError("Split changed")
    if (not np.array_equal(ids, [row["quesid"] for row in rows])
            or not np.array_equal(y, [int(row["FLD"][-1]) for row in rows])
            or len(np.unique(groups)) != len(y)):
        raise ValueError("Cohort changed")
    files = ["extension.md", "study/controls.py", "study/fit_primary.py", "study/clinical.py",
             "study/descriptors.py", "study/prepare.py", "study/descriptors.json", "reports/cohort-audit.json"]
    signature = hashlib.sha256("".join(digest(Path(f)) for f in files).encode()).hexdigest()
    clinical = clinical_matrix(rows)
    blocks = features(ids, audit, signature)
    combined = np.column_stack((clinical, blocks["original"]))
    for fold in range(5):
        for name in NAMED:
            fixed = Path(f"runs/primary/r00-f{fold}.tree.txt") if name in ("original", "dark", "bright") else None
            evaluate(name, fold, np.column_stack((clinical, blocks[name])), y, outer[0] == fold,
                     inner[0, fold], 20261208 + fold, ids, signature, fixed)
    for index in range(10):
        seed = 2026121600 + 10 * index
        permuted = np.random.default_rng(seed).permutation(y)
        part = partition(permuted, groups, 5, seed)
        for fold in range(5):
            test = part == fold
            split = np.full(len(y), -1, dtype=np.int8)
            split[~test] = partition(permuted[~test], groups[~test], 3, seed + 1 + fold)
            for key, block in (("clinical", clinical), ("combined", combined)):
                evaluate(f"perm{index:02d}-{key}", fold, block, permuted, test, split,
                         seed + fold, ids, signature)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(OUT / "worker.sqlite", timeout=0) as lock, threadpool_limits(limits=2):
        lock.execute("BEGIN EXCLUSIVE")
        main()
