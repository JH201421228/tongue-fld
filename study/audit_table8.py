"""Recompute Table 8 and test the ordering of held-out predictions."""
import csv
from pathlib import Path
import numpy as np
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
from ledger import IDS, Y, OUTER, table
import review_calibration_evidence as evidence


def main():
    # Refit each logistic regression using the independent implementation.
    # Compare regenerated tables in memory without changing prior reports.
    def compare(path, rows):
        with path.open(encoding="utf8") as stream:
            old = list(csv.DictReader(stream))
        assert len(old) == len(rows)
        for a, b in zip(old, rows):
            for k, x in b.items():
                if isinstance(x, str):
                    assert a[k] == x
                else:
                    np.testing.assert_allclose(float(a[k]), x, rtol=0, atol=1e-7)

    evidence.table = compare
    pred = evidence.audit()
    rows = []
    coeff = evidence.read("recalibration-fit.csv")
    for model in ("fusion", "ensemble"):
        for r in range(3):
            p, q = pred[model][r], pred[model + "_recal"][r]
            assert len(p) == len(IDS) == len(q) == 5717
            for f in range(5):
                mask = OUTER[r] == f
                param, = [x for x in coeff if x["model"] == model and x["tag"] == f"r{r:02d}-f{f}"]
                a, b = float(param["offset"]), float(param["slope"])
                assert b > 0
                # The original fusion mean was float32 before storage in the float64 array.
                held = p[mask].astype(np.float32 if model == "fusion" else np.float64)
                np.testing.assert_array_equal(held, p[mask])
                np.testing.assert_allclose(expit(np.float64(a) + np.float64(b) * logit(np.clip(held, 1e-6, 1-1e-6))),
                                           q[mask], atol=1e-10, rtol=0)
                np.testing.assert_array_equal(rankdata(p[mask]), rankdata(q[mask]))
                before, after = [roc_auc_score(Y[mask], v[mask]) for v in (p, q)]
                assert abs(before - after) < 1e-12
                rows.append(dict(model=model, repeat=r+1, fold=f+1, intercept=a, slope=b,
                                 auroc_before=before, auroc_after=after,
                                 changed_within_fold_ranks=0))
            print(model, r+1, roc_auc_score(Y,p), roc_auc_score(Y,q),
                  "changed pooled ranks", int(np.sum(rankdata(p) != rankdata(q))))
        print("mean AUROCs", [np.mean([roc_auc_score(Y,v) for v in pred[m]])
                                for m in (model, model+"_recal")])
    table(Path("reports/review/table8-ranks.csv"), rows)


if __name__ == "__main__":
    main()

