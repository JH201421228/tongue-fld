"""Exploratory diagnostics for the frozen models, with no refitting or model selection."""

from pathlib import Path
import csv
import json
import sys
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from scipy.special import expit
import lightgbm as lgb

here = Path(__file__).resolve().parent
root = here.parent
sys.path.insert(0, str(root / "study"))
from fit_primary import extract_features
from clinical import clinical_matrix
from ensemble import write
from threadpoolctl import threadpool_limits
import cv2

out = root / "runs/paper"
out.mkdir(parents=True, exist_ok=True)
cv2.setNumThreads(1)
rows = sorted(
    csv.DictReader(
        (root / "private/Physiological_Indicators_and_Labels.csv").open(encoding="utf-8-sig")
    ),
    key=lambda r: r["quesid"],
)
with np.load(root / "private/cohort/folds.npz") as data:
    ids, y, folds = (data[k] for k in ("ids", "y", "outer"))
assert np.array_equal(ids, [r["quesid"] for r in rows])
c = clinical_matrix(rows)
features, names = extract_features(
    ids, root / "private/Tongue_Images", json.loads((root / "study/descriptors.json").read_text())
)
matrix = np.column_stack((c, features))
allnames = [
    "Age",
    "Height",
    "Weight",
    "Waist",
    "Hip",
    "Systolic BP",
    "Diastolic BP",
    "Sex code",
    "BMI",
] + names
correlations = []
for j, name in enumerate(names):
    if np.ptp(features[:, j]) > 0:
        correlations.append(
            dict(
                feature=name,
                bmi=spearmanr(c[:, 8], features[:, j]).statistic,
                waist=spearmanr(c[:, 3], features[:, j]).statistic,
            )
        )
write(out / "correlations.csv", correlations)
magnitude = np.zeros(matrix.shape[1])
with threadpool_limits(limits=2):
    for fold in range(5):
        take = folds[0] == fold
        base = root / "runs/primary" / f"r00-f{fold}"
        booster = lgb.Booster(model_file=str(base.with_suffix(".tree.txt")))
        contrib = booster.predict(matrix[take], pred_contrib=True, num_threads=2)
        with np.load(base.with_suffix(".npz")) as z:
            assert np.allclose(expit(contrib.sum(1)), z["clinical_image"])
        magnitude += np.abs(contrib[:, :-1]).sum(0)
magnitude /= len(y)
order = np.argsort(magnitude)[::-1]
write(out / "shap.csv", [dict(feature=allnames[j], mean_absolute_shap=magnitude[j]) for j in order])
fig, ax = plt.subplots(figsize=(5.3, 3.1), layout="constrained")
idx = order[:8][::-1]
ax.barh([allnames[j].replace("_", " ") for j in idx], magnitude[idx], color="#365f78")
ax.set_xlabel("Mean absolute SHAP contribution (log odds)")
fig.savefig(out / "shap.pdf")
