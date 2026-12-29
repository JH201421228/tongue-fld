"""Verify the registered cohort and build the private 480-pixel cache."""

import csv
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path("private/restore-v3")
WEIGHTS = BASE / "model.safetensors"
WEIGHT_SHA = "a1aefa409b513cf209b085424eb3efffe4e4a9f511491bc2c12ea35209e6bb95"
CACHE_SIZE = 480
NONBLACK_THRESHOLD = 10
COLUMNS = ["Age", "Height", "Waist", "Hipline", "Weight", "SBP", "DBP"]


def crop(path) -> Image.Image:
    image = np.asarray(Image.open(path).convert("RGB"))
    selected = np.any(image > NONBLACK_THRESHOLD, axis=2)
    ys, xs = np.where(selected)
    if not len(ys):
        raise RuntimeError(f"empty tongue image: {path}")
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    return Image.fromarray(image[y0:y1, x0:x1])


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record(path, data):
    temp = path.with_suffix(".json.tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    os.replace(temp, path)


def save_arrays(path, **values):
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **values)
    os.replace(temp, path)


def load_inputs():
    audit = json.loads(Path("reports/cohort-audit.json").read_text())
    csv_path = Path("private/Physiological_Indicators_and_Labels.csv")
    if (
        hashlib.sha256(csv_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        != audit["csv_lf_sha256"]
    ):
        raise ValueError("Unexpected input release")
    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: row["quesid"])
    with np.load("private/cohort/folds.npz") as data:
        ids, y, outer, inner = (data[key] for key in ("ids", "y", "outer", "inner"))
    for key, values in (("inner", inner), ("outer", outer)):
        if hashlib.sha256(values.tobytes()).hexdigest() != audit[key + "_sha256"]:
            raise ValueError("Split fingerprint mismatch")
    if not np.array_equal(ids, [row["quesid"] for row in rows]) or not np.array_equal(
        y, [int(row["FLD"][-1]) for row in rows]
    ):
        raise ValueError("Participant alignment failed")
    if digest(WEIGHTS) != WEIGHT_SHA:
        raise ValueError("Pretrained weights differ")
    if len(ids) != 5717 or set(row["Gender"] for row in rows) != {"_1", "_2"}:
        raise ValueError("Unexpected clinical coding")
    clinical = np.array(
        [[float(row[k]) for k in COLUMNS] + [float(row["Gender"] == "_2")] for row in rows]
    )
    if not np.isfinite(clinical).all():
        raise ValueError("Nonfinite input")
    cache = BASE / "images.npy"
    manifest = BASE / "cache.json"
    if not manifest.exists():
        temp = BASE / "images.tmp.npy"
        arr = np.lib.format.open_memmap(
            temp, mode="w+", dtype=np.uint8, shape=(len(ids), 480, 480, 3)
        )
        inventory = hashlib.sha256()
        for i, name in enumerate(ids):
            path = Path("private/Tongue_Images") / name
            inventory.update(f"{name} {digest(path)}\n".encode())
            arr[i] = np.asarray(crop(path).resize((480, 480), Image.Resampling.BICUBIC))
            if i % 500 == 0:
                print("CACHE", i, flush=True)
        if inventory.hexdigest() != audit["image_inventory_sha256"]:
            raise ValueError("Raw image inventory mismatch")
        arr.flush()
        del arr
        os.replace(temp, cache)
        record(manifest, dict(raw=inventory.hexdigest(), sha256=digest(cache)))
    info = json.loads(manifest.read_text())
    if info["raw"] != audit["image_inventory_sha256"] or digest(cache) != info["sha256"]:
        raise ValueError("Image cache differs")
    return ids, y, outer, inner, clinical, np.load(cache, mmap_mode="c")


if __name__ == "__main__":
    x = load_inputs()
    print("VERIFIED", len(x[0]), x[-1].shape)
