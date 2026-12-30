"""Matched greyscale fusion. All training and evaluation use the RGB fit function."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import PIL
import sklearn
import timm
import torch
import torchvision
from grey_inputs import grey_cache
from restored import BACKBONE, fit
from restored_inputs import BASE, WEIGHT_SHA, digest, load_inputs, record, save_arrays
from restored_rules import SEEDS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=list(SEEDS))
    parser.add_argument("repeat", type=int, choices=range(3))
    parser.add_argument("fold", type=int, choices=range(5))
    args = parser.parse_args()
    arm, r, f = args.arm, args.repeat, args.fold
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.065)
    torch.backends.cudnn.benchmark = False
    inputs = load_inputs()
    grey, manifest = grey_cache(inputs[-1])
    inputs = (*inputs[:-1], grey)
    root = Path("runs/grey-fusion")
    folder = root / arm / f"r{r:02d}-f{f}"
    folder.mkdir(parents=True, exist_ok=True)
    env = dict(
        python=platform.python_version(),
        torch=str(torch.__version__),
        torchvision=str(torchvision.__version__),
        timm=timm.__version__,
        cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(),
        numpy=np.__version__,
        sklearn=sklearn.__version__,
        pillow=PIL.__version__,
        weights=WEIGHT_SHA,
        backbone=BACKBONE,
        cache=json.loads((BASE / "cache.json").read_text()),
        sources={
            name: digest(Path(name))
            for name in [
                "study/grey_fusion.py",
                "study/grey_inputs.py",
                "study/restored.py",
                "study/restored_inputs.py",
                "study/restored_rules.py",
                "reports/cohort-audit.json",
            ]
        },
    )
    env.update(modality="grey-fusion", greyscale=manifest)
    signature = hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()
    path = folder / "environment.json"
    if path.exists() and json.loads(path.read_text()) != env:
        raise ValueError("Environment differs")
    record(path, env)
    print("VERIFY", arm, r, f, env, flush=True)
    ids, y, outer, inner, _, _ = inputs

    train, test = np.flatnonzero(outer[r] != f), np.flatnonzero(outer[r] == f)
    split = inner[r, f]
    if not np.array_equal(split == -1, outer[r] == f) or set(split[train]) != {0, 1, 2}:
        raise ValueError("Inconsistent inner assignment")
    seed = SEEDS[arm]
    arm = "grey-" + arm
    selected = []
    oof = np.full(len(ids), np.nan)
    for k in range(3):
        valid = np.flatnonzero(split == k)
        fit_ids = np.flatnonzero((split >= 0) & (split != k))
        epoch, views = fit(folder / f"inner{k}", fit_ids, valid, seed, None, signature, arm, inputs)
        selected.append(epoch)
        oof[valid] = views.mean(1)
    duration = int(np.median(selected))
    if not np.isfinite(oof[train]).all():
        raise ValueError("Missing inner predictions")
    _, views = fit(folder / "refit0", train, test, seed, duration, signature, arm, inputs)
    save_arrays(
        folder / "heldout.npz",
        ids=ids[test],
        y=y[test],
        inner_ids=ids[train],
        inner_pred=oof[train],
        views=views,
        pred=views.mean(1),
        epochs=selected,
        signature=signature,
    )
    print("COMPLETE", arm, r, f, selected, flush=True)


if __name__ == "__main__":
    main()
