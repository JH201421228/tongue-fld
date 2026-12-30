"""Independent check of paired AUROCs by resampling rows and ranking with ties."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

REPORT = Path("reports/grey-fusion")
ARTICLE = Path("reports/article")


def records(path):
    with path.open(encoding="utf8", newline="") as stream:
        return list(csv.DictReader(stream))


def check(value, expected):
    np.testing.assert_allclose(value, np.asarray(expected, dtype=float), atol=1e-12, rtol=0)


def reconstruct(directory, ids, y, folds):
    """Rebuild each average directly from the raw test views in the saved precision."""
    repeats = []
    for r in range(3):
        seed_sums = np.zeros(len(ids), dtype=np.float64)
        for seed in ("first", "second", "third"):
            seen = np.zeros(len(ids), dtype=int)
            for f in range(5):
                idx = np.flatnonzero(folds[r] == f)
                path = Path("runs") / directory / seed / f"r{r:02d}-f{f}"
                with np.load(path / "heldout.npz", allow_pickle=False) as z:
                    np.testing.assert_array_equal(z["ids"], ids[idx])
                    np.testing.assert_array_equal(z["y"], y[idx])
                    v = z["views"]
                    if v.shape != (len(idx), 1 if directory == "matched-clinical" else 2):
                        raise ValueError("Unexpected test views")
                    p = v[:, 0] if v.shape[1] == 1 else (v[:, 0]+v[:, 1])/2
                    np.testing.assert_array_equal(z["pred"], p)
                    if not np.all((p >= 0) & (p <= 1)):
                        raise ValueError("Invalid probabilities")
                    seed_sums[idx] += p
                    seen[idx] += 1
            np.testing.assert_array_equal(seen, np.ones(len(ids), dtype=int))
        repeats.append(seed_sums / 3)
    return np.stack(repeats)


def auc(y, scores):
    cases = y == 1
    m = int(cases.sum())
    n = len(y) - m
    if not m or not n:
        raise ValueError("Missing class")
    ranks = rankdata(scores, axis=-1, method="average")
    return (ranks[..., cases].sum(axis=-1) - m*(m+1)/2) / (m*n)


def audit(reference_only):
    with np.load("private/cohort/folds.npz", allow_pickle=False) as z:
        ids, y, folds = z["ids"], z["y"], z["outer"]
    if len(np.unique(ids)) != 5717 or len(ids) != 5717 or y.sum() != 2027:
        raise ValueError("Cohort differs")
    sources = {"rgb_fusion": "restored", "clinical_net": "matched-clinical"}
    if not reference_only:
        progress = json.loads((REPORT / "progress.json").read_text())
        if [progress[k] for k in ("completed_fits", "seed_units", "final_models")] != [180,45,45]:
            raise SystemExit("Run the ledger after completion before verification")
        sources["grey_fusion"] = "grey-fusion"
    scores = np.stack([reconstruct(d, ids, y, folds) for d in sources.values()])
    points = auc(y, scores)
    brier = np.square(scores - y).mean(axis=-1)
    for i, name in enumerate(("fusion", "clinical_net")):
        row, = [row for row in records(ARTICLE/"performance-by-panel.csv")
                if row["panel_repeats"] == "3" and row["model"] == name]
        check([points[i].mean(), brier[i].mean()], [row["auroc"],row["brier"]])
    if not reference_only:
        rows = records(REPORT / "matched-repetitions.csv")
        if len(rows) != 9:
            raise ValueError("Expected three repeats for each model")
        for i, name in enumerate(sources):
            for r in range(3):
                row, = [a for a in rows if a["model"] == name and int(a["repeat"]) == r+1]
                check([points[i, r],brier[i, r]], [row["auroc"],row["brier"]])
    rng = np.random.default_rng(20261208)
    boot = np.empty((len(sources),2000))
    for j in range(2000):
        idx = rng.integers(len(y),size=len(y))
        boot[:, j] = auc(y[idx], scores[..., idx]).mean(axis=1)
    ref, = [a for a in records(ARTICLE/"matched-neural-contrasts.csv")
            if a["first"] == "fusion" and a["second"] == "clinical_net"]
    check((points[0]-points[1]).mean(),ref["auroc_difference"])
    check(np.percentile(boot[0]-boot[1],[2.5,97.5]),[ref["lower"],ref["upper"]])
    print("Verified RGB and clinical reference AUROC, Brier and 2,000 paired draws")
    if reference_only:
        return
    rows = records(REPORT / "paired-auroc.csv")
    for a,b in [(0,None),(1,None),(2,None),(0,2),(2,1)]:
        row, = [x for x in rows if (x["first"],x["second"]) ==
                (list(sources)[a],list(sources)[b] if b is not None else "")]
        values = boot[a] if b is None else boot[a] - boot[b]
        estimate = points[a] if b is None else points[a] - points[b]
        check(estimate.mean(), row["mean_auroc_or_difference"])
        check(np.percentile(values,[2.5,97.5]),[row["lower"],row["upper"]])
        if int(row["draws"]) != 2000:
            raise ValueError("Invalid draw count")
    if len(rows) != 5:
        raise ValueError("Unexpected contrasts")
    verified = {name: hashlib.sha256((REPORT/name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                for name in ("matched-repetitions.csv", "paired-auroc.csv", "progress.json")}
    manifest = REPORT / "verified-comparison.json"
    temp = manifest.with_suffix(".tmp")
    temp.write_text(json.dumps(verified, indent=2, sort_keys=True) + "\n", encoding="utf8")
    temp.replace(manifest)
    print("Verified all nine repetition rows and five paired-bootstrap estimates")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reference-only", action="store_true")
    audit(parser.parse_args().reference_only)
