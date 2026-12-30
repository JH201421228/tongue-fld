"""Internal consistency check for the matched networks' Brier scores."""
import csv

import numpy as np

from grey_audit import REPORT, reconstruct, records, check


def main():
    with np.load("private/cohort/folds.npz", allow_pickle=False) as z:
        ids, y, folds = z["ids"], z["y"], z["outer"]
    scores = np.stack([reconstruct(folder, ids, y, folds)
                       for folder in ("restored", "grey-fusion", "matched-clinical")])
    names = ["rgb_fusion", "grey_fusion", "clinical_net"]
    errors = (scores - y)**2
    for i, name in enumerate(names):
        reference = [r["brier"] for r in records(REPORT / "matched-repetitions.csv")
                     if r["model"] == name]
        check(errors[i].mean(axis=1), reference)
    losses = errors.mean(axis=1)
    paired = losses[:-1] - losses[1:]
    rng = np.random.default_rng(20261208)
    draws = np.empty((2000, 2))
    for j in range(len(draws)):
        idx = rng.integers(len(y), size=len(y))
        weights = np.bincount(idx, minlength=len(y))
        draws[j] = (paired @ weights) / len(y)
        direct = errors[:, :, idx].mean(axis=(1, 2))
        check(draws[j], direct[:-1] - direct[1:])
    with (REPORT / "brier-crosscheck.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["first", "second", "brier_difference", "lower", "upper", "draws"])
        for i in range(2):
            writer.writerow([names[i], names[i+1], paired[i].mean(),
                             *np.percentile(draws[:, i], [2.5, 97.5]), len(draws)])


if __name__ == "__main__":
    main()
