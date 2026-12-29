"""Conditional paired AUROC intervals, subgroup summaries, calibration and net benefit."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from clinical import clinical_matrix
from ensemble import write


def ranks(y, p):
    _, bins = np.unique(p, return_inverse=True)
    return bins[y == 1], bins[y == 0], int(bins.max()+1)


def auc_counts(index, case_weights, control_weights):
    pos, neg, size = index
    p = np.bincount(pos, weights=case_weights, minlength=size)
    n = np.bincount(neg, weights=control_weights, minlength=size)
    return p @ (np.cumsum(n) - 0.5*n) / (p.sum()*n.sum())


def intervals(y, groups, model_a, model_b, draws=2000):
    """Resample groups once per draw, sharing weights across arms and repetitions."""
    _, group_idx = np.unique(groups, return_inverse=True)
    count = int(group_idx.max()+1)
    pos, neg = group_idx[y==1], group_idx[y==0]
    a = [ranks(y,p) for p in model_a]
    b = [ranks(y,p) for p in model_b]
    rng = np.random.default_rng(20261208)
    boot = []
    for _ in range(draws):
        weights = np.bincount(rng.integers(count,size=count),minlength=count)
        pw, nw = weights[pos], weights[neg]
        if pw.sum() and nw.sum():
            boot.append(np.mean([auc_counts(ia,pw,nw)-auc_counts(ib,pw,nw) for ia,ib in zip(a,b)]))
    point = np.mean([roc_auc_score(y,x)-roc_auc_score(y,z) for x,z in zip(model_a,model_b)])
    return (point, *np.quantile(boot,[.025,.975]))


def main():
    with np.load("private/cohort/folds.npz") as z:
        ids, y, groups, outer = (z[k] for k in ("ids","y","groups","outer"))
    with Path("private/Physiological_Indicators_and_Labels.csv").open(encoding="utf-8-sig",newline="") as f:
        rows = sorted(csv.DictReader(f),key=lambda row:row["quesid"])
    if not np.array_equal(ids,[row["quesid"] for row in rows]):
        raise ValueError("Cohort ID mismatch")
    c = clinical_matrix(rows)
    tree=np.full(outer.shape,np.nan)
    clinical=tree.copy()
    neural=np.full((3,len(y)),np.nan)
    for r, part in enumerate(outer):
        for f in range(5):
            mask=part==f
            with np.load(f"runs/primary/r{r:02d}-f{f}.npz") as z:
                if not np.array_equal(z["ids"],ids[mask]): raise ValueError("Tree ID mismatch")
                tree[r,mask],clinical[r,mask]=z["clinical_image"],z["clinical"]
            if r<3:
                with np.load(f"runs/neural/r{r:02d}-f{f}/fusion/heldout.npz") as z:
                    if not np.array_equal(z["ids"],ids[mask]): raise ValueError("Neural ID mismatch")
                    neural[r,mask]=z["pred"]
    mean=(tree[:3]+neural)/2
    out=Path("runs/inference")
    out.mkdir(parents=True,exist_ok=True)
    contrasts=[]
    for name,a,b in (("add_descriptors",tree,clinical),("mean_vs_tree",mean,tree[:3]),
                     ("mean_vs_fusion",mean,neural)):
        diff,lo,hi=intervals(y,groups,a,b)
        contrasts.append(dict(contrast=name,repeats=len(a),gain=diff,pointwise_lower=lo,pointwise_upper=hi))
    write(out/"paired-conditional-intervals.csv",contrasts)
    age, sex, bmi=c[:,0],c[:,7],c[:,8]
    subgroup=[]
    for name, mask in (("BMI <23",bmi<23),("BMI 23 to <25",(bmi>=23)&(bmi<25)),
                       ("BMI 25+",bmi>=25),("Age <55",age<55),("Age 55+",age>=55),
                       ("Source sex 1",sex==0),("Source sex 2",sex==1)):
        diff,lo,hi=intervals(y[mask],groups[mask],tree[:,mask],clinical[:,mask])
        subgroup.append(dict(group=name,n=mask.sum(),positive=y[mask].sum(),gain=diff,lower=lo,upper=hi))
    write(out/"subgroup-gains.csv",subgroup)
    fig,axes=plt.subplots(1,2,figsize=(8,3.5),layout="constrained")
    calibration,decision=[],[]
    thresholds=np.linspace(.05,.40,36)
    for name, predictions in (("Clinical",clinical[:3]),("Clinical + image",tree[:3]),("Probability mean",mean)):
        nb=[]
        bins=[]
        for r,p in enumerate(predictions):
            idx=np.argsort(p,kind="stable")
            local=np.array([(p[g].mean(),y[g].mean()) for g in np.array_split(idx,10)])
            bins.append(local)
            for i,(x,v) in enumerate(local):
                calibration.append(dict(model=name,repeat=r,bin=i,predicted=x,observed=v))
            net=[]
            for cut in thresholds:
                d=p>=cut
                benefit=((d & (y==1)).sum()-(d & (y==0)).sum()*cut/(1-cut))/len(y)
                decision.append(dict(model=name,repeat=r,threshold=cut,net_benefit=benefit))
                net.append(benefit)
            nb.append(net)
        xy=np.mean(bins,axis=0)
        axes[0].plot(xy[:,0],xy[:,1],marker=".",label=name)
        axes[1].plot(thresholds,np.mean(nb,axis=0),label=name)
    axes[0].plot([0,1],[0,1],":",color=".5")
    axes[0].set(xlabel="Predicted probability",ylabel="Observed fraction")
    axes[1].plot(thresholds,y.mean()-(1-y.mean())*thresholds/(1-thresholds),"--",label="Refer all")
    axes[1].axhline(0,color=".5",linestyle=":",label="Refer none")
    axes[1].set(xlabel="Referral threshold",ylabel="Net benefit")
    axes[1].legend(fontsize=7,frameon=False)
    fig.savefig(out/"calibration-decision.pdf")
    plt.close(fig)
    write(out/"calibration.csv",calibration)
    write(out/"decision.csv",decision)


if __name__=="__main__":
    main()
