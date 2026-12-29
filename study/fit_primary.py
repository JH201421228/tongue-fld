"""Fit matched clinical and clinical-plus-image trees with nested model selection."""
import argparse
import csv
import hashlib
import json
import os
import sqlite3
from pathlib import Path

import cv2
import numpy as np
from lightgbm import LGBMClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, SplineTransformer
from threadpoolctl import threadpool_limits

from descriptors import extract_one
from prepare import RAW_SHA, digest
from clinical import clinical_matrix

GRID = [(leaves, rounds) for leaves in (7, 15, 31) for rounds in (200, 500)]


def extract_features(ids, images, config):
    rows = []
    names = None
    for name in ids:
        fields, values = extract_one(images / str(name), config)
        if len(fields) != 332 or (names is not None and fields != names):
            raise ValueError("Descriptor names or count changed")
        rows.append(values)
        names = fields
    return np.stack(rows), names


def estimator(kind, config, seed):
    if kind != "tree":
        steps = []
        if kind == "spline":
            steps.append(ColumnTransformer([("spline", SplineTransformer(n_knots=5, degree=3,
                         knots="quantile", include_bias=False), [3, 8])], remainder="passthrough"))
        return make_pipeline(*steps, StandardScaler(), LogisticRegression(C=config, max_iter=1000))
    leaves, rounds = config
    return LGBMClassifier(n_estimators=rounds, num_leaves=leaves, learning_rate=0.03,
                           reg_lambda=2.0, deterministic=True, force_col_wise=True,
                           n_jobs=2, verbosity=-1, random_state=seed)
def score(model, x):
    if isinstance(model, LGBMClassifier):
        return model.booster_.predict(x, num_threads=2)
    return model.predict_proba(x)[:, 1]


def select_model(x, y, inner, train, test, seed, kind, grid):
    best_score = -np.inf
    scores = []
    for config in grid:
        pred = np.full(len(y), np.nan)
        folds = []
        for k in range(3):
            fit = train & (inner != k)
            valid = train & (inner == k)
            model = estimator(kind, config, seed).fit(x[fit], y[fit])
            pred[valid] = score(model, x[valid])
            folds.append(roc_auc_score(y[valid], pred[valid]))
        mean_auc = float(np.mean(folds))
        scores.append(mean_auc)
        if mean_auc > best_score:
            best_score, best_config, best_oof = mean_auc, config, pred[train]
    _, sensitivity, threshold = roc_curve(y[train], best_oof, drop_intermediate=False)
    thresholds = {str(s): float(threshold[np.flatnonzero(sensitivity >= s)[0]]) for s in (0.9, 0.95)}
    fitted = estimator(kind, best_config, seed).fit(x[train], y[train])
    return score(fitted, x[test]), {"grid_auc": scores, "selected": best_config,
           "inner_auc": best_score, "thresholds": thresholds}, best_oof, fitted


def family(name):
    if name.startswith("grid_"):
        return "regional"
    if name.startswith(("gradient_", "laplacian_", "lbp_")):
        return "texture"
    if name.startswith(("mask_", "bbox_", "centroid_", "contour_")):
        return "geometry"
    return "colour"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", type=Path, required=True)
    p.add_argument("--images", type=Path, required=True)
    p.add_argument("--cohort", type=Path, default=Path("private/cohort"))
    p.add_argument("--output", type=Path, default=Path("runs/primary"))
    args = p.parse_args()
    cv2.setNumThreads(1)
    audit = json.loads((args.cohort / "audit.json").read_text())
    if audit["csv_file_sha256"] != digest(args.csv) or audit["csv_lf_sha256"] != RAW_SHA:
        raise ValueError("CSV and audit disagree")
    with np.load(args.cohort / "folds.npz", allow_pickle=False) as data:
        ids, y, outer, inner = (data[k] for k in ("ids", "y", "outer", "inner"))
    with args.csv.open(encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["quesid"])
    if not np.array_equal(ids, [r["quesid"] for r in rows]):
        raise ValueError("Participant order differs")
    args.output.mkdir(parents=True, exist_ok=True)
    c = clinical_matrix(rows)
    cfg = json.loads(Path(__file__).with_name("descriptors.json").read_text())
    image, names = extract_features(ids, args.images, cfg)
    print(f"Extracted {image.shape} image features", flush=True)
    models = {"clinical": (c,"tree",GRID), "clinical_image": (np.column_stack((c, image)),"tree",GRID),
              "image": (image,"tree",GRID), "bmi": (c[:, [8]],"linear",[1.0]),
              "waist": (c[:, [3]],"linear",[1.0]), "linear": (c,"linear",[0.1,1.0,10.0]),
              "spline": (c,"spline",[0.1,1.0,10.0])}
    families = np.array([family(n) for n in names])
    if set(families) != {"regional", "texture", "geometry", "colour"}:
        raise RuntimeError("Image family mismatch")
    for group in sorted(set(families)):
        subset = image[:,families == group]
        models[group] = (subset,"tree",GRID)
        models["clinical_" + group] = (np.column_stack((c, subset)),"tree",GRID)
    signature = hashlib.sha256()
    for filename in ("fit_primary.py", "prepare.py", "clinical.py", "descriptors.py",
                     "descriptors.json"):
        signature.update(Path(__file__).with_name(filename).read_bytes())
    for path in (Path("requirements/tabular.txt"), Path("protocol.md")):
        signature.update(path.read_bytes())
    for key in ("image_inventory_sha256", "csv_lf_sha256", "outer_sha256", "inner_sha256"):
        signature.update(audit[key].encode())
    fingerprint = signature.hexdigest()
    for rep, assignment in enumerate(outer):
        for fold in range(5):
            out = args.output / f"r{rep:02d}-f{fold}.npz"
            test = assignment == fold
            if out.exists():
                with np.load(out, allow_pickle=False) as saved:
                    if (json.loads(str(saved["metadata"])).get("fingerprint") != fingerprint
                            or not np.array_equal(saved["ids"], ids[test])
                            or not np.array_equal(saved["y"], y[test])
                            or any(not np.isfinite(saved[n]).all() for n in models)):
                        raise ValueError(f"Existing result differs: {out}")
                continue
            metadata, predictions = {"fingerprint": fingerprint}, {}
            for name, (x, kind, grid) in models.items():
                with threadpool_limits(limits=2):
                    pred, tuning, inner_pred, fitted = select_model(x, y, inner[rep, fold], ~test, test,
                                                20261208 + rep * 100 + fold, kind, grid)
                metadata[name], predictions[name] = tuning, pred
                if name == "clinical_image":
                    predictions["inner_clinical_image"] = inner_pred
                    fitted.booster_.save_model(str(out.with_suffix(".tree.txt")))
            metadata["best_clinical"] = max(("clinical","bmi","waist","linear","spline"),
                                             key=lambda n: metadata[n]["inner_auc"])
            temp = out.with_suffix(".tmp.npz")
            np.savez_compressed(temp, ids=ids[test], y=y[test], inner_ids=ids[~test],
                                metadata=json.dumps(metadata), **predictions)
            os.replace(temp, out)
            print(f"Complete: repeat {rep}, fold {fold}", flush=True)


if __name__ == "__main__":
    Path("runs").mkdir(exist_ok=True)
    with sqlite3.connect("runs/tabular-lock.sqlite", timeout=0) as lock:
        lock.execute("BEGIN EXCLUSIVE")
        main()
