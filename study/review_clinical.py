"""Clinical-only matched ablation, CPU float32. Resume between completed fits."""
import copy
import csv
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import roc_auc_score
from restored_inputs import COLUMNS, record, save_arrays, digest
from restored_rules import SEEDS, schedule, stop
from ledger import IDS, Y, OUTER, INNER, audit

ROOT = Path("runs/matched-clinical")


def fit(folder, train, test, seed, duration, arm, raw, signature):
    folder.mkdir(parents=True, exist_ok=True)
    spec = dict(signature=signature, seed=seed, duration=duration, arm=arm,
                training_size=len(train), evaluation_size=len(test))
    if (folder/"spec.json").exists():
        assert json.loads((folder/"spec.json").read_text()) == spec
    record(folder/"spec.json", spec)
    out = folder/"predictions.npz"
    if out.exists():
        with np.load(out) as z:
            np.testing.assert_array_equal(z["ids"], IDS[test])
            assert str(z["signature"]) == signature
            return int(z["epoch"]), z["views"][:, 0]
    torch.manual_seed(seed)
    np.random.seed(seed)
    sd = raw[train, :7].std(0)
    scaled = (raw[:, :7]-raw[train, :7].mean(0))/np.where(sd < 1e-8, 1, sd)
    x = torch.tensor(np.column_stack([scaled, 1-raw[:,7], raw[:,7]]), dtype=torch.float32)
    y = torch.tensor(Y, dtype=torch.long)
    train_tensor, valid = torch.tensor(train), torch.tensor(test)
    count = np.bincount(Y[train])
    weights = torch.tensor((len(train)/(2*count))**0.9, dtype=torch.float32)
    net = nn.Sequential(nn.Linear(9,64), nn.GELU(), nn.Dropout(.2), nn.Linear(64,64),
                        nn.Dropout(.2), nn.Linear(64,256), nn.GELU(), nn.Dropout(.2), nn.Linear(256,2))
    ema = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=5e-4, weight_decay=.05, foreach=True)
    history = []
    best, best_auc = 0, -1
    print("START", folder, seed, flush=True)
    for epoch in range(1, (duration or 100)+1):
        if duration is None and stop(epoch-1, best):
            break
        start = time.monotonic()
        lr = float(5e-4*schedule(epoch))
        opt.param_groups[0]["lr"] = lr
        total = 0.
        batches = train_tensor[torch.randperm(len(train))[:len(train)//16*16]].view(-1,16)
        for idx in batches:
            xb, yb = x[idx], y[idx]
            mixed = np.random.rand() < .5
            if mixed:
                lam = float(np.random.beta(.2, .2))
                perm = torch.randperm(16)
                xb = lam*xb + (1-lam)*xb[perm]
            opt.zero_grad(set_to_none=True)
            logits = net(xb)
            loss = F.cross_entropy(logits, yb, weight=weights, label_smoothing=.05)
            if mixed:
                loss = lam*loss + (1-lam)*F.cross_entropy(logits, yb[perm], weight=weights, label_smoothing=.05)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5., error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), .001)
            total += loss.item()
        auc = ce = None
        if duration is None:
            probs = ema(x[valid]).softmax(1)[:,1]
            auc = float(roc_auc_score(Y[test], probs.numpy()))
            ce = F.binary_cross_entropy(probs.clamp(1e-6,1-1e-6),y[valid].float()).item()
            if auc > best_auc + 1e-6:
                best, best_auc, prediction = epoch, auc, probs.numpy()
        history.append(dict(epoch=epoch, train_loss=total/len(batches), validation_auc=auc,
                            validation_loss=ce, head_lr=lr, seconds=time.monotonic()-start))
        record(folder/"epochs.json",history)
        print(folder, epoch, total/len(batches), auc, history[-1]["seconds"], flush=True)
    if duration is not None:
        best = duration
        prediction = ema(x[valid]).softmax(1)[:,1].numpy()
        torch.save(ema.state_dict(),folder/"model.pt")
    assert np.isfinite(prediction).all()
    save_arrays(out, ids=IDS[test], views=prediction[:,None], epoch=best, signature=signature)
    return best, prediction


def main():
    torch.set_num_threads(1)
    source = Path("private/Physiological_Indicators_and_Labels.csv")
    import hashlib
    assert hashlib.sha256(source.read_bytes().replace(b"\r\n",b"\n")).hexdigest() == audit["csv_lf_sha256"]
    with source.open(encoding="utf-8-sig",newline="") as stream:
        rows = sorted(csv.DictReader(stream),key=lambda row:row["quesid"])
    np.testing.assert_array_equal(IDS,[r["quesid"] for r in rows])
    np.testing.assert_array_equal(Y,[int(r["FLD"][-1]) for r in rows])
    raw = np.array([[float(r[k]) for k in COLUMNS]+[float(r["Gender"]=="_2")] for r in rows])
    assert np.isfinite(raw).all()
    env = dict(python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
               sklearn=sklearn.__version__, modality="clinical-only", device="cpu",
               sources={s:digest(Path("study")/s) for s in ("review_clinical.py","restored_inputs.py","restored_rules.py","ledger.py")})
    signature = hashlib.sha256(json.dumps(env,sort_keys=True).encode()).hexdigest()
    for r in range(3):
        for f in range(5):
            split = INNER[r, f]
            np.testing.assert_array_equal(split==-1,OUTER[r]==f)
            train, test = np.flatnonzero(split>=0), np.flatnonzero(split==-1)
            for arm,seed in SEEDS.items():
                unit = ROOT/arm/f"r{r:02d}-f{f}"
                unit.mkdir(exist_ok=True,parents=True)
                if (unit/"environment.json").exists():
                    assert json.loads((unit/"environment.json").read_text()) == env
                record(unit/"environment.json",env)
                chosen, oof = [], np.full(len(Y),np.nan)
                for k in range(3):
                    valid = np.flatnonzero(split==k)
                    idx = np.flatnonzero((split>=0)&(split!=k))
                    epoch, oof[valid] = fit(unit/f"inner{k}",idx,valid,seed,None,arm,raw,signature)
                    chosen.append(epoch)
                assert np.isfinite(oof[train]).all()
                _,p = fit(unit/"refit0",train,test,seed,int(np.median(chosen)),arm,raw,signature)
                save_arrays(unit/"heldout.npz", ids=IDS[test], y=Y[test],inner_ids=IDS[train],
                            inner_pred=oof[train],views=p[:,None],pred=p,epochs=chosen,signature=signature)
                print("COMPLETE",unit,chosen,flush=True)

if __name__=="__main__":
    main()
