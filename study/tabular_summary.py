"""Out-of-fold performance for clinical controls and the four image families."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score
from ensemble import write


def main():
    with np.load("private/cohort/folds.npz") as z:
        ids, y, outer, groups = (z[k] for k in ("ids","y","outer","groups"))
    summaries, points, gains = [], [], []
    for r, partition in enumerate(outer):
        scores, decisions = {}, {}
        for f in range(5):
            test = partition == f
            with np.load(f"runs/primary/r{r:02d}-f{f}.npz", allow_pickle=False) as z:
                if not np.array_equal(z["ids"],ids[test]) or not np.array_equal(z["y"],y[test]):
                    raise ValueError("Participant alignment failure")
                meta = json.loads(str(z["metadata"]))
                for name, settings in meta.items():
                    if not isinstance(settings,dict):
                        continue
                    pred=z[name]
                    for label in ([name,"selected_clinical"] if name==meta["best_clinical"] else [name]):
                        scores.setdefault(label,np.full(len(y),np.nan))[test]=pred
                        for t,cut in settings["thresholds"].items():
                            decisions.setdefault((label,t),np.zeros(len(y),bool))[test]=pred>=cut
        auc={n:roc_auc_score(y,p) for n,p in scores.items()}
        for n,p in scores.items():
            summaries.append(dict(repeat=r,model=n,auroc=auc[n],brier=brier_score_loss(y,p),
                                  gain_vs_clinical_tree=auc[n]-auc["clinical"],
                                  gain_vs_inner_selected_clinical=auc[n]-auc["selected_clinical"]))
        for (n,t),d in decisions.items():
            points.append(dict(repeat=r,model=n,target=float(t),sensitivity=d[y==1].mean(),
                          specificity=(~d[y==0]).mean(),ppv=y[d].mean() if d.any() else None,
                          npv=(1-y[~d]).mean() if (~d).any() else None,
                          referrals_per_1000=1000*d.mean(),missed_per_1000=1000*((y==1)&~d).mean()))
        gains.append({n:auc["clinical_"+n]-auc["clinical"] for n in ("colour","regional","geometry","texture")})
    out=Path("runs/tabular-summary")
    out.mkdir(parents=True,exist_ok=True)
    write(out/"performance.csv",summaries)
    write(out/"operating-points.csv",points)
    write(out/"feature-family-gains.csv",[dict(repeat=i,**row) for i,row in enumerate(gains)])
    fig,ax=plt.subplots(figsize=(5,3),layout="constrained")
    for j,name in enumerate(gains[0]):
        values=[row[name] for row in gains]
        ax.scatter(values,np.full(len(values),j),s=12,alpha=.4,color="#255885")
        ax.plot(np.mean(values),j,"D",color="#122e48")
    ax.axvline(0,color="0.5",lw=1)
    ax.set(yticks=range(4),yticklabels=list(gains[0]),xlabel="Paired AUROC gain over the clinical tree")
    fig.savefig(out/"feature-family-gains.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
