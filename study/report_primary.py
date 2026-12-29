"""Summarize the 50 paired held-out primary fits after every fold has completed."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve


MODELS = ("clinical", "clinical_image")


def write_table(path, rows):
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def load_runs(cohort, runs):
    with np.load(cohort / "folds.npz", allow_pickle=False) as data:
        ids, y, outer = data["ids"], data["y"], data["outer"]
    scores = np.full((2, *outer.shape), np.nan)
    decisions = np.zeros((2, 2, *outer.shape), dtype=bool)
    fingerprints = set()
    fold_aucs = []
    for rep, partition in enumerate(outer):
        for fold in range(5):
            test = partition == fold
            with np.load(runs / f"r{rep:02d}-f{fold}.npz", allow_pickle=False) as data:
                if not np.array_equal(data["ids"], ids[test]) or not np.array_equal(data["y"], y[test]):
                    raise ValueError("Fold and scored records disagree")
                meta = json.loads(str(data["metadata"]))
                fingerprints.add(meta["fingerprint"])
                row = {"repeat": rep, "fold": fold}
                for m, name in enumerate(MODELS):
                    pred = data[name]
                    if pred.shape != (int(test.sum()),) or not np.all((pred >= 0) & (pred <= 1)):
                        raise ValueError("Invalid predictions")
                    scores[m, rep, test] = pred
                    row[name] = roc_auc_score(y[test], pred)
                    for t, target in enumerate(("0.9", "0.95")):
                        decisions[m, t, rep, test] = pred >= meta[name]["thresholds"][target]
                row["paired_gain"] = row[MODELS[1]] - row[MODELS[0]]
                fold_aucs.append(row)
    if len(fingerprints) != 1 or not np.isfinite(scores).all():
        raise ValueError("Incomplete or incompatible runs")
    return y, scores, decisions, fold_aucs


def ratio(num, den):
    return num / den if den else None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohort", type=Path, default=Path("private/cohort"))
    p.add_argument("--runs", type=Path, default=Path("runs/primary"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    y, scores, decisions, fold_aucs = load_runs(args.cohort, args.runs)
    operating, by_repeat = [], []
    for rep in range(scores.shape[1]):
        row = {"repeat": rep}
        for m, name in enumerate(MODELS):
            pred = scores[m, rep]
            row[name + "_auc"] = roc_auc_score(y, pred)
            row[name + "_brier"] = brier_score_loss(y, pred)
            for t, target in enumerate((0.9, 0.95)):
                refer = decisions[m, t, rep]
                tp = int(y[refer].sum())
                fp = int(refer.sum()) - tp
                fn = int(y.sum()) - tp
                tn = len(y) - tp - fp - fn
                operating.append(dict(repeat=rep, model=name, target_sensitivity=target,
                                      sensitivity=ratio(tp, tp+fn), specificity=ratio(tn, tn+fp),
                                      ppv=ratio(tp, tp+fp), npv=ratio(tn, tn+fn),
                                      referrals_per_1000=1000 * refer.mean(),
                                      missed_per_1000=1000 * fn / len(y)))
        row["paired_gain"] = row["clinical_image_auc"] - row["clinical_auc"]
        by_repeat.append(row)
    grid = np.linspace(0, 1, 201)
    roc_rows = []
    for m, name in enumerate(MODELS):
        curves = []
        for pred in scores[m]:
            fpr, tpr, _ = roc_curve(y, pred)
            curves.append(np.interp(grid, fpr, tpr))
        roc_rows.extend(dict(model=name, false_positive_rate=x, mean_sensitivity=z)
                        for x, z in zip(grid, np.mean(curves, axis=0)))
    args.output.mkdir(parents=True, exist_ok=False)
    write_table(args.output / "paired_folds.csv", fold_aucs)
    write_table(args.output / "paired_repeats.csv", by_repeat)
    write_table(args.output / "operating_points.csv", operating)
    write_table(args.output / "roc_curve.csv", roc_rows)
    gains = [r["paired_gain"] for r in by_repeat]
    print(f"Mean paired AUROC gain: {np.mean(gains):.5f}, repeat SD: {np.std(gains, ddof=1):.5f}")


if __name__ == "__main__":
    main()
