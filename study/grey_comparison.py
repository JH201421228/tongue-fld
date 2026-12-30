"""Paired sensitivity analysis. Never report a partial set of seed units."""
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, brier_score_loss
from ledger import IDS, Y, OUTER, table
from restored_rules import SEEDS
from paired_inference import ranks, auc_counts

REPORT = Path("reports/grey-fusion")
MODELS = {"rgb_fusion": "restored", "grey_fusion": "grey-fusion",
          "clinical_net": "matched-clinical"}


def read_predictions(source):
    p = np.full((3, len(Y)), np.nan)
    for r, fold in enumerate(OUTER[:3]):
        for f in range(5):
            test = fold == f
            predictions = []
            for arm in SEEDS:
                path = Path("runs") / source / arm / f"r{r:02d}-f{f}" / "heldout.npz"
                with np.load(path) as z:
                    np.testing.assert_array_equal(z["ids"], IDS[test])
                    np.testing.assert_array_equal(z["y"], Y[test])
                    np.testing.assert_array_equal(z["inner_ids"], IDS[~test])
                    assert z["views"].shape == (test.sum(), 1 if source == "matched-clinical" else 2)
                    np.testing.assert_array_equal(z["pred"], z["views"].mean(axis=1))
                    predictions.append(z["pred"].astype(float))
            p[r, test] = np.mean(predictions, axis=0)
    assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
    return p


def compare(models, labels, draws=2000):
    point = {k: np.array([roc_auc_score(labels, a) for a in v]) for k,v in models.items()}
    order = {k: [ranks(labels,a) for a in v] for k,v in models.items()}
    n = len(labels)
    rng = np.random.default_rng(20261208)
    sampled = {k: np.empty(draws) for k in models}
    for i in range(draws):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        pos, neg = weights[labels == 1], weights[labels == 0]
        for k, rows in order.items():
            sampled[k][i] = np.mean([auc_counts(q,pos,neg) for q in rows])
            if i == 0:
                direct = np.mean([roc_auc_score(labels, a, sample_weight=weights) for a in models[k]])
                np.testing.assert_allclose(sampled[k][i], direct, atol=1e-12, rtol=0)
    intervals = []
    for a,b in [(k,None) for k in models] + [("rgb_fusion","grey_fusion"),("grey_fusion","clinical_net")]:
        diff = point[a] if b is None else point[a]-point[b]
        boot = sampled[a] if b is None else sampled[a]-sampled[b]
        lo,hi = np.quantile(boot,[0.025,0.975])
        intervals.append(dict(first=a,second=b or "",mean_auroc_or_difference=diff.mean(),
                              lower=lo,upper=hi,draws=draws))
    return intervals


def main():
    progress = json.loads((REPORT/"progress.json").read_text())
    if (progress["completed_fits"],progress["seed_units"],progress["final_models"]) != (180,45,45):
        raise SystemExit("Awaiting 180 verified fits and 45 complete refits")
    arrays = {k: read_predictions(v) for k,v in MODELS.items()}
    rows = [dict(model=k,repeat=i+1,auroc=roc_auc_score(Y,p),brier=brier_score_loss(Y,p))
            for k,v in arrays.items() for i,p in enumerate(v)]
    intervals = compare(arrays,Y)
    table(REPORT/"matched-repetitions.csv",rows)
    table(REPORT/"paired-auroc.csv",intervals)
    for row in intervals:
        print(row)


if __name__ == "__main__":
    main()

