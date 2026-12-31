"""Conditional participant-bootstrap intervals for joint logistic calibration.

Use the original out-of-fold probabilities. Each draw resamples the same
participants in the six models and three repetitions. Refit the two-parameter
evaluation regression on each repetition, holding prediction models and their
training-fold recalibration functions fixed. Release only summary statistics.
"""
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import root
from scipy.special import expit, logit

BASE = Path(__file__).resolve().parents[1]
REPORT = BASE / "reports" / "review"
MODELS = ("clinical", "clinical_image", "fusion", "fusion_recal", "ensemble", "ensemble_recal")
DRAWS = 2000
SEED = 20261208


def predictions(base):
    with np.load(base / "private/cohort/folds.npz") as data:
        y, ids, splits = (data[k] for k in ("y", "ids", "outer"))
    if len(y) != 5717 or y.sum() != 2027 or len(np.unique(ids)) != len(ids):
        raise ValueError("Unexpected cohort")
    p = np.full((len(MODELS), 3, len(y)), np.nan)
    for r in range(3):
        for f in range(5):
            test = splits[r] == f
            with np.load(base / f"runs/primary/r{r:02d}-f{f}.npz") as z:
                np.testing.assert_array_equal(ids[test], z["ids"])
                np.testing.assert_array_equal(y[test], z["y"])
                for i in range(2):
                    p[i, r, test] = z[MODELS[i]]
        with np.load(base / f"runs/review/recal-{r}.npz") as z:
            np.testing.assert_array_equal(ids, z["ids"])
            for i in range(2, len(MODELS)):
                p[i, r] = z[MODELS[i]]
    if not (np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1):
        raise ValueError("Missing or invalid probabilities")
    return y.astype(float), logit(np.clip(p, 1e-6, 1 - 1e-6))


def solve(x, y, weights, start):
    """Fit intercept and slope jointly for a block of frequency weights."""
    a, b = np.broadcast_to(start, (len(weights), 2)).copy().T
    for _ in range(40):
        prob = expit(a[:, None] + b[:, None] * x)
        grad = weights * (y - prob)
        g0, g1 = grad.sum(1), (grad * x).sum(1)
        if max(abs(g0).max(), abs(g1).max()) < 1e-8:
            return np.column_stack((a, b))
        h = weights * prob * (1 - prob)
        h00, h01, h11 = h.sum(1), (h*x).sum(1), (h*x*x).sum(1)
        det = h00*h11 - h01*h01
        if np.any(det <= 0):
            raise ArithmeticError("Singular calibration fit")
        a += (g0*h11 - g1*h01) / det
        b += (g1*h00 - g0*h01) / det
    raise ArithmeticError("Calibration solver did not converge")


def reference(x, y, idx):
    """Independent score equation solution on the explicitly repeated rows."""
    design = np.column_stack([np.ones(len(idx)), x[idx]])
    check = root(lambda b: design.T @ (expit(design @ b) - y[idx]), [0., 1.])
    if not check.success or max(abs(check.fun)) > 1e-5:
        raise ArithmeticError("Reference fit failed")
    return check.x


def estimate(y, logits, draws=DRAWS, block=32):
    rng = np.random.default_rng(SEED)
    n = len(y)
    scores = logits.reshape(-1, n)
    full = np.array([solve(x, y, np.ones((1, n)), [0., 1.])[0] for x in scores])
    samples = np.empty((draws, len(scores), 2))
    for lo in range(0, draws, block):
        stop = min(lo + block, draws)
        idx = rng.integers(n, size=(stop - lo, n))
        counts = np.asarray([np.bincount(row, minlength=n) for row in idx], dtype=float)
        for j, x in enumerate(scores):
            est = solve(x, y, counts, full[j])
            samples[lo:stop, j] = est
            if lo == 0 or stop == draws:
                for k in {0, len(idx)-1}:
                    np.testing.assert_allclose(est[k], reference(x, y, idx[k]), atol=1e-7, rtol=0)
    reps = logits.shape[1]
    means = samples.reshape(draws, -1, reps, 2).mean(axis=2)
    return full.reshape(-1, reps, 2).mean(1), np.quantile(means, [.025, .975], axis=0)


def main():
    y, logits = predictions(BASE)
    point, (lower, upper) = estimate(y, logits)
    with (REPORT / "calibration-summary.csv").open(encoding="utf-8-sig") as fp:
        original = {row["model"]: row for row in csv.DictReader(fp)}
    rows = []
    for j, name in enumerate(MODELS):
        for k, metric in enumerate(("joint_intercept", "slope")):
            np.testing.assert_allclose(point[j, k], float(original[name][metric]), atol=1e-6, rtol=0)
            vals = [f"{v[j,k]:.8f}" for v in (point, lower, upper)]
            rows.append([name, metric, *vals, len(y), 3, DRAWS, SEED])
    with (REPORT / "joint-calibration-intervals.csv").open("w", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["model", "metric", "estimate", "lower", "upper", "n", "repeats", "draws", "seed"])
        writer.writerows(rows)
    print("Verified all calibration point estimates and bootstrap reference fits.")


if __name__ == "__main__":
    main()
