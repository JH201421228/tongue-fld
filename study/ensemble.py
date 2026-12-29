"""Evaluate a fixed-weight ensemble on strictly matched out-of-fold records."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve


def write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    with np.load("private/cohort/folds.npz", allow_pickle=False) as z:
        ids, y, outer = z["ids"], z["y"], z["outer"][:3]
    metrics, ops = [], []
    grid = np.linspace(0, 1, 201)
    curves = {}
    for r, partition in enumerate(outer):
        scores, decisions = {}, {}
        for f in range(5):
            t = partition == f
            directory = Path(f"runs/neural/r{r:02d}-f{f}")
            with (np.load(f"runs/primary/r{r:02d}-f{f}.npz") as tree,
                  np.load(directory / "fusion/heldout.npz") as fusion,
                  np.load(directory / "image/heldout.npz") as image):
                for z in (tree, fusion, image):
                    if not (np.array_equal(z["ids"], ids[t]) and np.array_equal(z["y"], y[t])
                            and np.array_equal(z["inner_ids"], ids[~t])):
                        raise ValueError("Mismatch in outer or inner predictions")
                values = {"Tree + image": (tree["clinical_image"], tree["inner_clinical_image"]),
                          "ConvNeXt + clinical": (fusion["pred"], fusion["inner_pred"]),
                          "ConvNeXt image only": (image["pred"], image["inner_pred"])}
                values["Probability mean"] = tuple(0.5*(a+b) for a,b in zip(
                    values["Tree + image"], values["ConvNeXt + clinical"]))
                for name, (p, inner) in values.items():
                    if not (np.all((p >= 0)&(p <= 1)) and np.all((inner >= 0)&(inner <= 1))):
                        raise ValueError("Invalid probabilities")
                    scores.setdefault(name, np.full(len(y), np.nan))[t] = p
                    pos = np.sort(inner[y[~t] == 1])[::-1]
                    for target in (.9, .95):
                        cutoff = pos[int(np.ceil(target*len(pos)))-1]
                        decisions.setdefault((name,target), np.zeros(len(y), bool))[t] = p >= cutoff
        auc = {name:roc_auc_score(y,p) for name,p in scores.items()}
        for name,p in scores.items():
            metrics.append(dict(repeat=r, model=name, auroc=auc[name],
                           difference_vs_tree=auc[name]-auc["Tree + image"],
                           difference_vs_fusion=auc[name]-auc["ConvNeXt + clinical"],
                           brier=brier_score_loss(y,p)))
            fpr, tpr, _ = roc_curve(y,p)
            curves.setdefault(name, []).append(np.interp(grid,fpr,tpr))
        for (name,target),d in decisions.items():
            ops.append(dict(repeat=r, model=name, target_sensitivity=target,
                            sensitivity=d[y==1].mean(), specificity=(~d[y==0]).mean(),
                            referrals_per_1000=1000*d.mean(), missed_per_1000=1000*((y==1)&~d).mean()))
    out = Path("runs/ensemble-summary")
    out.mkdir(parents=True, exist_ok=True)
    write(out/"metrics.csv",metrics)
    write(out/"operating-points.csv",ops)
    fig, ax = plt.subplots(figsize=(5, 4.2), layout="constrained")
    for name, rows in curves.items():
        ax.plot(grid,np.mean(rows,axis=0),label=name)
    ax.plot([0,1],[0,1],linestyle=":",color="0.5")
    ax.set(xlabel="False-positive rate", ylabel="Sensitivity", xlim=(0,1), ylim=(0,1))
    ax.legend(loc="lower right",frameon=False)
    fig.savefig(out/"roc.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
