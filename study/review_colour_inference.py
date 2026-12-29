"""Conditional, paired participant bootstrap for the colour and file controls."""

import csv
from pathlib import Path

import numpy as np
from ledger import IDS, OUTER, Y, table
from paired_inference import auc_counts, ranks
from sklearn.metrics import roc_auc_score

ROOT = Path("reports/review")
N = len(Y)
MODELS = {
    "clinical": "primary",
    "clinical_image": "primary",
    "grey": "colour",
    "balanced": "colour",
    "bytes": "metadata",
    "file": "metadata",
    "block_clinical": "blocked",
    "block_combined": "blocked",
}


def extract():
    curves = {}
    with (ROOT / "controls-repeats.csv").open() as fp:
        records = {
            (r["mode"], r["model"], int(r["repeat"])): float(r["auroc"])
            for r in csv.DictReader(fp)
        }
    for name, mode in MODELS.items():
        partitions = (
            OUTER
            if mode != "blocked"
            else [
                np.repeat(
                    np.arange(5), [len(v) for v in np.array_split(np.arange(N), 5)]
                )
            ]
        )
        scores = np.full((len(partitions), N), np.nan)
        key = name.removeprefix("block_")
        for r, part in enumerate(partitions):
            for f in range(5):
                idx = part == f
                path = (
                    f"runs/primary/r{r:02d}-f{f}.npz"
                    if mode == "primary"
                    else f"runs/review/{mode}/r{r:02d}-{key}-f{f}.npz"
                )
                with np.load(path, allow_pickle=False) as z:
                    np.testing.assert_array_equal(z["ids"], IDS[idx])
                    np.testing.assert_array_equal(z["y"], Y[idx])
                    scores[r, idx] = z[key if mode == "primary" else "pred"]
            assert np.isfinite(scores[r]).all() and np.all(
                (scores[r] >= 0) & (scores[r] <= 1)
            )
            if mode != "primary":
                np.testing.assert_allclose(
                    roc_auc_score(Y, scores[r]),
                    records[mode, key, r + 1],
                    atol=1e-12,
                    rtol=0,
                )
        curves[name] = scores
    return curves


def main():
    curves = extract()
    actual = {
        k: np.array([roc_auc_score(Y, p) for p in arr]) for k, arr in curves.items()
    }
    idx = {k: [ranks(Y, p) for p in v] for k, v in curves.items()}
    rng = np.random.default_rng(20261208)
    draws = {k: np.empty(2000) for k in curves}
    pos = Y == 1
    for i in range(2000):
        w = np.bincount(rng.integers(N, size=N), minlength=N)
        pw, nw = w[pos], w[~pos]
        for k, rr in idx.items():
            draws[k][i] = np.mean([auc_counts(rank, pw, nw) for rank in rr])
            if i == 0:
                direct = np.mean(
                    [roc_auc_score(Y, p, sample_weight=w) for p in curves[k]]
                )
                np.testing.assert_allclose(draws[k][i], direct, atol=1e-12, rtol=0)
    pairs = [
        ("clinical_image", "clinical"),
        ("grey", "clinical"),
        ("balanced", "clinical"),
        ("clinical_image", "grey"),
        ("clinical_image", "balanced"),
        ("block_combined", "block_clinical"),
        ("file", "bytes"),
    ]
    result = []
    for a, b in [(m, None) for m in curves] + pairs:
        v = actual[a] if b is None else actual[a] - actual[b]
        samples = draws[a] if b is None else draws[a] - draws[b]
        lo, hi = np.quantile(samples, [0.025, 0.975])
        result.append(
            dict(
                first=a,
                second=b or "",
                repetitions=len(v),
                estimate=v.mean(),
                lower=lo,
                upper=hi,
            )
        )
        print(a, b, *(round(x, 6) for x in (v.mean(), lo, hi)))
    table(ROOT / "colour-intervals.csv", result)
    table(
        ROOT / "colour-paired.csv",
        [
            dict(
                repeat=r + 1,
                **{k: v[r] for k, v in actual.items() if len(v) > 1},
                grey_gain=actual["grey"][r] - actual["clinical"][r],
                balanced_gain=actual["balanced"][r] - actual["clinical"][r],
                original_gain=actual["clinical_image"][r] - actual["clinical"][r],
            )
            for r in range(10)
        ],
    )


if __name__ == "__main__":
    main()
