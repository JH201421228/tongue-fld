"""Verify review outputs and export only aggregate metrics and audit histories."""
import csv
import json
import re
from pathlib import Path
import numpy as np
from ledger import IDS, Y, OUTER, INNER, digest, save, table, metrics
from restored_rules import SEEDS, stop
from restored_ledger import selected

OUT = Path("reports/review")
BASE = Path("runs")
HASHES = {}


def key(path):
    return path.relative_to(BASE).as_posix()


def check(path):
    HASHES[key(path)]=digest(path)


def neural(name):
    root = BASE/name
    out = OUT/name
    out.mkdir(parents=True,exist_ok=True)
    epochs,folds,pooled = [],[],[]
    specs={}
    arms = [""] if name=="gao" else list(SEEDS)
    units=fits=0
    for r,part in enumerate(OUTER[:3]):
        dist={a:np.full(len(Y),np.nan) for a in arms}
        for f in range(5):
            test=part==f
            for arm in arms:
                unit=root/arm/f"r{r:02d}-f{f}"
                if not unit.exists(): continue
                if (unit/"environment.json").exists():
                    specs[key(unit)]=json.loads((unit/"environment.json").read_text())
                choices=[]
                for k in range(4):
                    folder=unit/(f"inner{k}" if k<3 else "refit0")
                    if not (folder/"spec.json").exists(): continue
                    spec=json.loads((folder/"spec.json").read_text())
                    specs[key(folder)]=spec
                    assert spec["seed"]==(SEEDS[arm] if arm else 20261228)
                    valid=INNER[r,f]==k if k<3 else test
                    assert spec["evaluation_size"]==valid.sum()
                    assert spec["training_size"]==(~(test|valid)).sum()
                    if k==3:
                        assert len(choices)==3 and spec["duration"]==int(np.median(choices))
                    if not (folder/"epochs.json").exists(): continue
                    rows=json.loads((folder/"epochs.json").read_text())
                    for i,row in enumerate(rows,1):
                        assert i==row["epoch"] and np.isfinite(row["train_loss"])
                        if k==3: assert row["validation_loss"] is None
                        epochs.append(dict(unit=key(folder),**row))
                    path=folder/"predictions.npz"
                    if not path.exists(): continue
                    with np.load(path) as z:
                        np.testing.assert_array_equal(z["ids"],IDS[valid])
                        p=z["views"] if arm else z["pred"]
                        assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
                        chosen=int(z["epoch"])
                    if k<3:
                        if arm: assert chosen==selected(rows,True)
                        else:
                            assert len(rows)==120
                            assert chosen==1+np.argmin([x["validation_loss"] for x in rows])
                        choices.append(chosen)
                    else: assert chosen==len(rows)==spec["duration"]
                    spec["chosen_epoch"]=chosen
                    fits+=1
                    check(path)
                path=unit/"heldout.npz"
                if not path.exists(): continue
                assert len(choices)==3
                with np.load(path) as z:
                    np.testing.assert_array_equal(z["ids"],IDS[test])
                    np.testing.assert_array_equal(z["inner_ids"],IDS[~test])
                    np.testing.assert_array_equal(z["y"],Y[test])
                    np.testing.assert_array_equal(z["epochs"],choices)
                    assert np.isfinite(z["inner_pred"]).all()
                    p=z["pred"]
                    if arm: np.testing.assert_allclose(p,z["views"].mean(1))
                    dist[arm][test]=p
                    folds.append(dict(repeat=r+1,fold=f,seed=arm or "gao",**metrics(Y[test],p)))
                check(path)
                units+=1
        if all(np.isfinite(p).all() for p in dist.values()):
            for arm,p in dist.items():
                pooled.append(dict(repeat=r+1,model=arm or "gao",**metrics(Y,p)))
            if len(arms)>1:
                pooled.append(dict(repeat=r+1,model="seed_mean",**metrics(Y,np.mean(list(dist.values()),0))))
    table(out/"epochs.csv",epochs)
    table(out/"folds.csv",folds)
    table(out/"repeats.csv",pooled)
    save(out/"specs.json",specs)
    if (root/"events.tsv").exists():
        events=(root/"events.tsv").read_text().splitlines()
        assert all(re.fullmatch(r"[0-9TZ:-]+\t[a-f0-9]{40}\t[\w/-]+\t[a-z-]+\t[0-9-]+\t[0-9-]+",l) for l in events)
        (out/"events.tsv").write_text("\n".join(events)+"\n")
    if name=="gao" and (root/"pilot.log").exists():
        save(out/"synthetic.json",[json.loads(s) for s in (root/"pilot.log").read_text().splitlines()])
    for path in root.rglob("model.pt"):
        check(path)
    progress=dict(epochs=len(epochs),completed_fits=fits,planned_fits=60*len(arms),completed_units=units)
    if name=="gao" and (out/"disposition.json").exists():
        info=json.loads((out/"disposition.json").read_text())
        assert info["completed_epochs"]==len(epochs) and fits==units==0
        assert digest(BASE/info["checkpoint"])==info["sha256"]
        assert int((root/"EXIT").read_text())==info["exit"]
        progress["status"]=info["status"]
    return progress


def controls():
    folds,rows,details=[],[],{}
    for mode,models in [("blocked",["clinical","combined"]),("colour",["grey","balanced"]),("metadata",["bytes","file"])]:
        for r in range(1 if mode=="blocked" else 10):
            for model in models:
                oof=np.full(len(Y),np.nan)
                for f in range(5):
                    path=BASE/"review"/mode/f"r{r:02d}-{model}-f{f}.npz"
                    if not path.exists(): continue
                    idx=np.array_split(np.arange(len(Y)),5)[f] if mode=="blocked" else np.flatnonzero(OUTER[r]==f)
                    with np.load(path) as z:
                        np.testing.assert_array_equal(z["ids"],IDS[idx])
                        np.testing.assert_array_equal(z["y"],Y[idx])
                        oof[idx]=z["pred"]
                        meta=json.loads(str(z["metadata"]))
                        m=metrics(Y[idx],z["pred"])
                        assert abs(meta["auc"]-m["auroc"]) < 1e-10
                        folds.append(dict(mode=mode,repeat=r+1,fold=f,model=model,**m))
                        details[key(path)]=meta
                    check(path)
                if np.isfinite(oof).all():
                    rows.append(dict(mode=mode,repeat=r+1,model=model,**metrics(Y,oof)))
    table(OUT/"controls-folds.csv",folds)
    table(OUT/"controls-repeats.csv",rows)
    save(OUT/"control-selection.json",details)
    return {m:sum(row["mode"]==m for row in folds) for m in ["colour","blocked","metadata"]}


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    progress={name:neural(name) for name in ("matched-image","matched-clinical","gao")}
    progress["cpu"]=controls()
    for path in (BASE/"review").glob("*.npz"): check(path)
    receipt=BASE/"review"/"backup-receipt.json"
    if receipt.exists():
        for k,v in json.loads(receipt.read_text()).items():
            if not re.fullmatch(r"(matched-image|gao)/[a-z0-9/-]+/(resume|model)\.pt",k):
                raise ValueError("Unrecognized local checkpoint")
            if (BASE/k).exists():
                check(BASE/k)
                assert HASHES[k]==v
    save(OUT/"private-sha256.json",HASHES)
    save(OUT/"progress.json",progress)
    print(progress)
