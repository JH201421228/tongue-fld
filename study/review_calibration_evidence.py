"""Independent outer-fold audit, conditional paired intervals, and Figure 6."""
from pathlib import Path
import csv
import numpy as np
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from ledger import IDS, Y, OUTER, INNER, table
from restored_rules import SEEDS

OUT=Path("reports/review")
N=len(Y)
def read(file):
    with (OUT/file).open() as stream:
        return list(csv.DictReader(stream))


def logistic(y,p):
    x=logit(np.clip(p.astype(float),1e-6,1-1e-6)).reshape(-1,1)
    m=LogisticRegression(penalty=None,solver="newton-cg",tol=1e-10,max_iter=300).fit(x,y)
    return float(m.intercept_[0]),float(m.coef_[0,0])


def audit():
    scores=read("recalibration.csv")
    params=read("recalibration-fit.csv")
    pred={}
    for r in range(3):
        with np.load(f"runs/review/recal-{r}.npz") as z:
            np.testing.assert_array_equal(z["ids"],IDS)
            for k in z.files:
                if k!="ids": pred.setdefault(k,[]).append(z[k])
        for name in ("clinical","clinical_image"):
            pred.setdefault(name,[]).append(np.full(N,np.nan))
        for f in range(5):
            tag=f"r{r:02d}-f{f}"
            test=OUTER[r]==f
            assert np.array_equal(INNER[r,f]==-1,test)
            with np.load(f"runs/primary/{tag}.npz") as z:
                np.testing.assert_array_equal(z["ids"],IDS[test])
                np.testing.assert_array_equal(z["inner_ids"],IDS[~test])
                for name in ("clinical","clinical_image"):
                    pred[name][r][test]=z[name]
                itree=z["inner_clinical_image"]
            inner,outer,one=[],[],[]
            for arm in SEEDS:
                unit=Path("runs/restored")/arm/tag
                with np.load(unit/"heldout.npz") as z:
                    np.testing.assert_array_equal(z["inner_ids"],IDS[~test])
                    np.testing.assert_array_equal(z["ids"],IDS[test])
                    np.testing.assert_array_equal(z["y"],Y[test])
                    inner.append(z["inner_pred"])
                    outer.append(z["views"].astype(float).mean(axis=1))
                    one.append(z["views"][:,0].astype(float))
                for fold in range(3):
                    idx=INNER[r,f]==fold
                    with np.load(unit/f"inner{fold}"/"predictions.npz") as z:
                        np.testing.assert_array_equal(z["ids"],IDS[idx])
                        np.testing.assert_allclose(z["views"][:,0],inner[-1][idx[~test]],atol=1e-7,rtol=0)
            a=np.mean(inner,axis=0)
            b=np.mean(outer,axis=0)
            for k,tr,te in [("fusion",a,b),("fusion_single",a,np.mean(one,axis=0)),
                            ("ensemble",(a+itree)/2,(b+pred["clinical_image"][r][test])/2)]:
                np.testing.assert_allclose(pred[k][r][test],te,atol=2e-7,rtol=0)
                alpha,beta=logistic(Y[~test],tr)
                row,=[x for x in params if x["tag"]==tag and x["model"]==k]
                np.testing.assert_allclose([alpha,beta],[float(row["offset"]),float(row["slope"])],atol=2e-6,rtol=0)
                q=expit(alpha+beta*logit(np.clip(te,1e-6,1-1e-6)))
                np.testing.assert_allclose(q,pred[k+"_recal"][r][test],atol=2e-6,rtol=0)
    pred={k:np.array(v) for k,v in pred.items()}
    rows,deciles,curve=[],[],[]
    for k,arr in pred.items():
        assert arr.shape==(3,N) and np.isfinite(arr).all()
        for r,p in enumerate(arr,1):
            a,b=logistic(Y,p)
            measures=dict(auroc=roc_auc_score(Y,p),mean=p.mean(),joint_intercept=a,slope=b,brier=np.mean((Y-p)**2))
            if k not in ("clinical","clinical_image"):
                row,=[x for x in scores if x["model"]==k and int(x["repeat"])==r]
                for j,v in measures.items(): assert abs(v-float(row[j]))<2e-6
            for dec,idx in enumerate(np.array_split(np.argsort(p,kind="stable"),10),1):
                deciles.append(dict(model=k,repeat=r,bin=dec,predicted=p[idx].mean(),observed=Y[idx].mean()))
            for cut in np.arange(5,41)/100:
                benefit=np.mean((p>=cut)*(Y-cut)/(1-cut))
                curve.append(dict(model=k,repeat=r,threshold=cut,net_benefit=benefit))
                if cut==.2: measures["nb20"]=benefit
            rows.append(dict(model=k,repeat=r,**measures))
    for item in read("recalibration-benefit.csv"):
        row,=[x for x in curve if x["model"]==item["model"] and x["repeat"]==int(item["repeat"])
                   and x["threshold"]==float(item["threshold"])]
        assert abs(row["net_benefit"]-float(item["net_benefit"]))<1e-12
    summary=[dict(model=k,**{field:np.mean([r[field] for r in rows if r["model"]==k])
             for field in measures}) for k in pred]
    table(OUT/"calibration-summary.csv",summary)
    table(OUT/"calibration-deciles.csv",deciles)
    table(OUT/"calibration-curves.csv",curve)
    table(OUT/"calibration-check.csv",rows)
    return pred


def intervals(pred):
    rng=np.random.default_rng(20261208)
    pairs=[("fusion_recal","fusion"),("ensemble_recal","ensemble"),
           ("ensemble","fusion"),("ensemble_recal","fusion_recal")]
    values={}
    for a,b in pairs:
        x,z=pred[a],pred[b]
        values[(a,b,"brier")]=((x-Y)**2-(z-Y)**2).mean(0)
        values[(a,b,"net_benefit_0.20")]=(((x>=.20).astype(int)-(z>=.20))*(Y-.20)/.80).mean(0)
    m=np.array(list(values.values()))
    samples=np.array([m[:,rng.integers(N,size=N)].mean(1) for _ in range(2000)])
    delta=[]
    for i,((a,b,metric),v) in enumerate(values.items()):
        lo,hi=np.quantile(samples[:,i],[.025,.975])
        delta.append(dict(first=a,second=b,metric=metric,difference=v.mean(),lower=lo,upper=hi))
    table(OUT/"calibration-contrasts.csv",delta)


if __name__=="__main__":
    intervals(audit())
