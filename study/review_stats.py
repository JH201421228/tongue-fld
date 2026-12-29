"""Recalibration learned within each outer training set and subgroup estimates."""
import numpy as np
from scipy.optimize import brentq, root
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score
from ledger import table, metrics
from review_controls import cohort, REPORT, OUT
from restored_inputs import save_arrays
from restored_rules import SEEDS


def logits(p):
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    return logit(np.clip(p,1e-6,1-1e-6))


def calibrate(y,p):
    a = np.column_stack([np.ones(len(p)),logits(p)])
    fit = root(lambda b: a.T @ (expit(a@b)-y),[0,1])
    assert fit.success and np.max(np.abs(fit.fun)) < 1e-5
    return fit.x


def main():
    ids,y,outer,_,c,_ = cohort()
    REPORT.mkdir(parents=True,exist_ok=True)
    clinical,combined = (np.full(outer.shape,np.nan) for _ in range(2))
    scores,params,net = [],[],[]
    for r,part in enumerate(outer):
        probs = {name:np.full(len(y),np.nan) for name in
                 ["fusion","fusion_recal","ensemble","ensemble_recal","fusion_single","fusion_single_recal"]}
        for f in range(5):
            tag = f"r{r:02d}-f{f}"
            test = part==f
            with np.load(f"runs/primary/{tag}.npz") as z:
                np.testing.assert_array_equal(ids[test],z["ids"])
                np.testing.assert_array_equal(y[test],z["y"])
                clinical[r,test],combined[r,test] = z["clinical"],z["clinical_image"]
                if r>=3: continue
                np.testing.assert_array_equal(z["inner_ids"],ids[~test])
                itree = z["inner_clinical_image"]
            ins,outs,single = [],[],[]
            for arm in SEEDS:
                with np.load(f"runs/restored/{arm}/{tag}/heldout.npz") as z:
                    np.testing.assert_array_equal(ids[test],z["ids"])
                    np.testing.assert_array_equal(ids[~test],z["inner_ids"])
                    np.testing.assert_array_equal(y[test],z["y"])
                    ins.append(z["inner_pred"])
                    outs.append(z["pred"])
                    single.append(z["views"][:,0])
            a,b = np.mean(ins,0),np.mean(outs,0)
            for name,inner,held in [("fusion",a,b),("fusion_single",a,np.mean(single,0)),
                                     ("ensemble",(a+itree)/2,(b+combined[r,test])/2)]:
                alpha,beta = calibrate(y[~test],inner)
                assert beta>0
                probs[name][test]=held
                probs[name+"_recal"][test]=expit(alpha+beta*logits(held))
                params.append(dict(tag=tag,model=name,offset=alpha,slope=beta,n_fit=len(inner)))
        if r>=3: continue
        save_arrays(OUT/f"recal-{r}.npz",ids=ids,**probs)
        for name,p in probs.items():
            alpha,beta=calibrate(y,p)
            citl=brentq(lambda v:expit(v+logits(p)).mean()-y.mean(),-30,30)
            scores.append(dict(repeat=r+1,model=name,**metrics(y,p),mean=p.mean(),
                               joint_intercept=alpha,slope=beta,intercept_fixed_slope_1=citl))
            for cut in np.arange(5,41)/100:
                treated=p>=cut
                nb=((y[treated]==1).sum()-(y[treated]==0).sum()*cut/(1-cut))/len(y)
                net.append(dict(repeat=r+1,model=name,threshold=cut,net_benefit=nb))
    table(REPORT/"recalibration.csv",scores)
    table(REPORT/"recalibration-fit.csv",params)
    table(REPORT/"recalibration-benefit.csv",net)
    age,sex,bmi=c[:,0],c[:,7],c[:,8]
    rows=[]
    for name,mask in [("BMI <23",bmi<23),("BMI 23 to <25",(bmi>=23)&(bmi<25)),("BMI 25+",bmi>=25),
                      ("Age <55",age<55),("Age 55+",age>=55),("Male",sex==0),("Female",sex==1)]:
        base,full = [np.mean([roc_auc_score(y[mask],p[mask]) for p in model]) for model in (clinical,combined)]
        rows.append(dict(group=name,n=mask.sum(),positive=y[mask].sum(),clinical=base,combined=full,gain=full-base))
    table(REPORT/"subgroup-auroc.csv",rows)

if __name__=="__main__":
    main()
