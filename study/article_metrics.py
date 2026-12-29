"""Reconstruct the three-seed manuscript comparisons from verified private folds."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from clinical import clinical_matrix
from paired_inference import intervals
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import t as student
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedShuffleSplit, train_test_split

root = Path(__file__).resolve().parents[1]
out = root / "runs/manuscript"
sup = out / "supplement"
sup.mkdir(parents=True, exist_ok=True)


def read(path):
    with path.open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


def tex(name, rows):
    (out / (name + ".tex")).write_text(
        "\n".join(" & ".join(map(str, row)) + r" \\" for row in rows) + "\n",
        encoding="utf-8",
    )


z = np.load(root / "private/cohort/folds.npz")
ids, y, outer, groups = [z[k] for k in ("ids", "y", "outer", "groups")]
raw = sorted(
    read(root / "private/Physiological_Indicators_and_Labels.csv"),
    key=lambda r: r["quesid"],
)
assert np.array_equal(ids, [r["quesid"] for r in raw])
c = clinical_matrix(raw)
co = []
for j, label in enumerate(
    [
        "Age (years)",
        "Height (cm)",
        "Weight (kg)",
        "Waist (cm)",
        "Hip (cm)",
        "Systolic BP (mmHg)",
        "Diastolic BP (mmHg)",
        "Female (\\%)",
        "BMI (kg/m$^2$)",
    ]
):
    a, b = c[y == 0, j], c[y == 1, j]
    if j == 7:
        fmt = lambda x: f"{100 * x.mean():.1f}"
        sd = np.sqrt((a.mean() * (1 - a.mean()) + b.mean() * (1 - b.mean())) / 2)
    else:
        fmt = lambda x: f"{x.mean():.1f} ({x.std(ddof=1):.1f})"
        sd = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
    co.append([label, fmt(a), fmt(b), f"{(b.mean() - a.mean()) / sd:.2f}"])
tex("cohort-rows", co)
P = defaultdict(list)
D = defaultdict(list)
folds = defaultdict(list)
for r, part in enumerate(outer):
    pr = {}
    dec = {}
    for k in range(5):
        test = part == k
        with np.load(root / "runs/primary" / f"r{r:02}-f{k}.npz") as t:
            assert np.array_equal(ids[test], t["ids"]) and np.array_equal(
                y[test], t["y"]
            )
            m = json.loads(str(t["metadata"]))
            for name in list(m) + ["selected_clinical"]:
                key = m["best_clinical"] if name == "selected_clinical" else name
                if not isinstance(m[key], dict):
                    continue
                pr.setdefault(name, np.zeros(len(y)))[test] = t[key]
                for target, th in m[key]["thresholds"].items():
                    dec.setdefault((name, float(target)), np.zeros(len(y), bool))[
                        test
                    ] = t[key] >= th
            innert = t["inner_clinical_image"]
        if r < 3:
            bp = {}
            ip = {}
            seeds = ("first", "second", "third")
            for source, label in (("restored", "fusion"), ("matched-image", "image_net"),
                                  ("matched-clinical", "clinical_net")):
                outer_seeds, inner_seeds = [], []
                for seed in seeds:
                    file = root / "runs" / source / seed / f"r{r:02}-f{k}"
                    with np.load(file / "heldout.npz") as n:
                        assert np.array_equal(n["ids"], ids[test])
                        assert np.array_equal(n["inner_ids"], ids[~test])
                        assert np.array_equal(n["y"], y[test])
                        outer_seeds.append(n["pred"].astype(float))
                        inner_seeds.append(n["inner_pred"].astype(float))
                        if source == "restored":
                            bp[seed], ip[seed] = outer_seeds[-1], inner_seeds[-1]
                bp[label] = np.mean(outer_seeds, axis=0)
                ip[label] = np.mean(inner_seeds, axis=0)
            for obj, tree in [(bp, pr["clinical_image"][test]), (ip, innert)]:
                obj["ensemble"] = (obj["fusion"] + tree) / 2
            for name, ph in bp.items():
                pr.setdefault(name, np.zeros(len(y)))[test] = ph
                for target in [0.9, 0.95]:
                    pos = np.sort(ip[name][y[~test] == 1])[::-1]
                    dec.setdefault((name, target), np.zeros(len(y), bool))[test] = (
                        ph >= pos[int(np.ceil(target * len(pos))) - 1]
                    )
        for name, p in pr.items():
            folds[name].append(roc_auc_score(y[test], p[test]))
    for key, p in pr.items():
        P[key].append(p)
    for key, d in dec.items():
        D[key].append(d)


def save(path, rows):
    with path.open("w", newline="", encoding="utf8") as handle:
        csv.writer(handle).writerows(rows)


rep = {k: [roc_auc_score(y, v) for v in P[k]] for k in P}
save(
    out / "fold-performance.csv",
    [["repeat", "fold", "n", "positive", "negative"] + list(P)]
    + [
        [
            r + 1,
            k + 1,
            np.count_nonzero(part == k),
            int(np.sum(y[part == k])),
            np.count_nonzero(y[part == k] == 0),
        ]
        + [folds[n][5 * r + k] if len(P[n]) > r else "" for n in P]
        for r, part in enumerate(outer)
        for k in range(5)
    ],
)
save(
    sup / "ensemble-summary-metrics.csv",
    [
        [
            "model",
            "repeat",
            "n",
            "auroc",
            "brier",
            "average_precision",
            "gain_vs_clinical_logistic",
        ]
    ]
    + [
        [
            n,
            r + 1,
            len(y),
            rep[n][r],
            brier_score_loss(y, p),
            average_precision_score(y, p),
            rep[n][r] - rep["linear"][r],
        ]
        for n in P
        for r, p in enumerate(P[n])
    ],
)
save(
    sup / "ensemble-summary-operating-points.csv",
    [
        [
            "model",
            "repeat",
            "target",
            "sensitivity",
            "specificity",
            "PPV",
            "NPV",
            "TP",
            "FP",
            "TN",
            "FN",
        ]
    ]
    + [
        [
            n,
            r + 1,
            t,
            d[y == 1].mean(),
            (~d[y == 0]).mean(),
            y[d].mean(),
            1 - y[~d].mean(),
            sum(d & (y == 1)),
            sum(d & (y == 0)),
            sum(~d & (y == 0)),
            sum(~d & (y == 1)),
        ]
        for n in P
        for t in [0.9, 0.95]
        for r, d in enumerate(D[n, t])
    ],
)
raw = list(
    csv.DictReader(
        (root / "private/Physiological_Indicators_and_Labels.csv").open(
            encoding="utf-8-sig"
        )
    )
)
lab = np.array([r["FLD"] for r in raw])
_, pool = next(
    StratifiedShuffleSplit(n_splits=1, test_size=1144, random_state=20260717).split(
        np.arange(len(raw)), lab
    )
)
_, subset = train_test_split(
    np.sort(pool), test_size=0.5, random_state=20260719, stratify=lab[np.sort(pool)]
)
with np.load(root / "private/cohort/folds.npz") as z:
    ids, y, outer = (z[k] for k in ("ids", "y", "outer"))
mask = np.isin(ids, [raw[i]["quesid"] for i in subset])
assert mask.sum() == 572 and y[mask].sum() == 203
print(
    "subset",
    [
        (n, round(float(np.mean([roc_auc_score(y[mask], p[mask]) for p in P[n]])), 5))
        for n in ("clinical", "clinical_image", "fusion", "ensemble")
    ],
)
print("primary sd", np.std(np.subtract(rep["clinical_image"], rep["clinical"]), ddof=1))
contrasts = [
    ("Combined vs clinical tree", "clinical_image", "clinical", 10),
    ("Combined vs logistic", "clinical_image", "linear", 10),
    ("Combined vs spline", "clinical_image", "spline", 10),
    ("Fusion vs clinical tree", "fusion", "clinical", 3),
    ("Fusion vs spline", "fusion", "spline", 3),
    ("Fusion vs combined", "fusion", "clinical_image", 3),
    ("Ensemble vs combined", "ensemble", "clinical_image", 3),
    ("Ensemble vs fusion", "ensemble", "fusion", 3),
]
cis = []
ps = []
for lab, a, b, n in contrasts:
    g, l, u = intervals(y, groups, P[a][:n], P[b][:n])
    d = np.subtract(folds[a][: 5 * n], folds[b][: 5 * n])
    pval = 2 * student.sf(
        abs(np.mean(d) / (np.std(d, ddof=1) * np.sqrt(1 / len(d) + 0.25))), len(d) - 1
    )
    cis.append([lab, n, g, l, u])
    ps.append(pval)
    print(lab, g, l, u, pval, flush=True)
inds = np.argsort(ps)
adj = np.zeros(len(ps))
adj[inds] = np.minimum(
    1, np.maximum.accumulate(np.array(ps)[inds] * np.arange(len(ps), 0, -1))
)
print("adjusted", adj)

save(
    sup / "paired-contrasts.csv",
    [
        [
            "contrast",
            "repetitions",
            "pooled_difference",
            "lower",
            "upper",
            "fold_p",
            "holm_8",
        ]
    ]
    + [line + [p, q] for line, p, q in zip(cis, ps, adj)],
)


for name in ("clinical", "clinical_image", "fusion", "ensemble"):
    for target in (0.9, 0.95):
        D[name, target] = np.asarray(D[name, target])
data = {n: np.array(vals) for n, vals in P.items()}
names = dict(
    zip(
        "bmi waist linear spline clinical selected_clinical image clinical_image clinical_net image_net first second third fusion ensemble".split(),
        [
            "BMI only",
            "Waist only",
            "Clinical logistic",
            "Clinical spline",
            "Clinical tree",
            "Selected clinical",
            "Image descriptors",
            "Combined tree",
            "Clinical network",
            "Image network",
            "Fusion seed 1",
            "Fusion seed 2",
            "Fusion seed 3",
            "Fusion (3 seeds)",
            "Ensemble",
        ],
    )
)

indices = ["clinical", "clinical_image", "fusion", "ensemble"]
calcsv = [
    [
        "model",
        "repeat",
        "mean_probability",
        "intercept",
        "intercept_low",
        "intercept_high",
        "slope",
        "slope_low",
        "slope_high",
    ]
]
for n, lab in names.items():
    for i, p in enumerate(data[n]):
        x = np.c_[np.ones(len(y)), logit(np.clip(p, 1e-7, 1 - 1e-7))]

        def obj(b):
            eta = x @ b
            return np.sum(np.logaddexp(0, eta) - y * eta), x.T @ (expit(eta) - y)

        b = minimize(obj, [0.0, 1.0], jac=True, method="BFGS", tol=1e-7).x
        assert max(abs(obj(b)[1])) < 0.001
        prob = expit(x @ b)
        V = np.linalg.inv(x.T @ ((prob * (1 - prob))[:, None] * x))
        s = x * (y - prob)[:, None]
        se = np.sqrt(np.diag(V @ (s.T @ s) @ V))
        calcsv.append(
            [n, i + 1, p.mean()]
            + [a for v, e in zip(b, se) for a in [v, v - 1.96 * e, v + 1.96 * e]]
        )
        if i < 3 and n in indices:
            print(n, i + 1, round(p.mean(), 5), b.round(4))
save(sup / "calibration-by-repeat.csv", calcsv)
ci = [
    [
        "comparison",
        "repetitions",
        "sensitivity_target",
        "quantity",
        "difference",
        "lower_95",
        "upper_95",
    ]
]
diffs = []
for a, b, R in [
    ("clinical_image", "clinical", 10),
    ("fusion", "clinical_image", 3),
    ("ensemble", "fusion", 3),
]:
    for t in [0.9, 0.95]:
        u = D[a, t][:R].astype(float) - D[b, t][:R]
        for key, arr in [("referrals_per_1000", u), ("misses_per_1000", -u * y)]:
            ci.append([a + " minus " + b, R, t, key])
            diffs.append(1000 * arr.mean(axis=0))
    ci.append([a + " minus " + b, R, "", "brier"])
    diffs.append(((data[a][:R] - y) ** 2 - (data[b][:R] - y) ** 2).mean(axis=0))
diffs = np.array(diffs)
rng = np.random.default_rng(20261208)
boots = []
for j in range(2000):
    ids = rng.integers(len(y), size=len(y))
    boots.append(diffs @ np.bincount(ids, minlength=len(y)) / len(y))
for row, v, (lo, hi) in zip(
    ci[1:], diffs.mean(axis=1), np.quantile(boots, [0.025, 0.975], axis=0).T
):
    row.extend([v, lo, hi])
    print(row[0], row[2], row[3], np.round(row[-3:], 6))
save(sup / "paired-clinical-outcomes.csv", ci)
save(
    sup / "performance-by-panel.csv",
    [
        [
            "panel_repeats",
            "model",
            "auroc",
            "gain_vs_linear",
            "brier",
            "sd_fold",
            "sd_repeat",
        ]
    ]
    + [
        [
            R,
            k,
            np.mean(rep[k][:R]),
            np.mean(np.subtract(rep[k][:R], rep["linear"][:R])),
            np.mean([brier_score_loss(y, p) for p in P[k][:R]]),
            np.std(folds[k][: 5 * R], ddof=1),
            np.std(rep[k][:R], ddof=1),
        ]
        for R in [10, 3]
        for k in names
        if len(P[k]) >= R
    ],
)

# Secondary, paired, descriptive intervals. Keep the eight fold tests separate.
rows = [["first", "second", "repetitions", "auroc_difference", "lower", "upper"]]
for a, b in [("fusion", "clinical_net"), ("fusion", "image_net"), ("image_net", "clinical_net")]:
    rows.append([a, b, 3, *intervals(y, groups, P[a], P[b])])
save(sup / "matched-neural-contrasts.csv", rows)
for name in ("clinical_net", "image_net", "fusion"):
    for target in (0.9, 0.95):
        scores = []
        for d in D[name, target]:
            scores.append((d[y==1].mean(), (~d[y==0]).mean(), y[d].mean(), 1-y[~d].mean()))
        print(name, target, np.mean(scores, axis=0))
print(rows)
