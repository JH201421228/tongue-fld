"""Nested fine-tuning and paired outer inference for ConvNeXt-Tiny."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision import transforms as T
from torchvision.models import convnext_tiny
from filelock import FileLock

from clinical import clinical_matrix

WEIGHTS = Path("private/convnext_tiny-983f1562.pth")
WEIGHT_SHA = "983f1562536e84ff750a1576fb08e54de751dbf2e17c0d8a4a13704341fdcd3d"
RATES = (3e-5, 1e-4)
MIN_EPOCHS = 50
MAX_EPOCHS = 100
PATIENCE = 15


def should_stop(completed, best_epoch):
    return completed >= MIN_EPOCHS and completed - best_epoch >= PATIENCE


class Tongues(Dataset):
    def __init__(self, ids, x, y, positions, training):
        self.ids, self.x, self.y, self.positions = ids, x, y, positions
        ops = [T.Resize((224, 224), antialias=True)]
        if training:
            ops.append(T.RandomHorizontalFlip())
        self.transform = T.Compose(ops + [T.ToTensor(), T.Normalize(
            (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, n):
        i = self.positions[n]
        with Image.open(Path("private/Tongue_Images") / str(self.ids[i])) as img:
            rgb = self.transform(img.convert("RGB"))
        return rgb, self.x[i], np.float32(self.y[i])


class Model(nn.Module):
    def __init__(self, fusion, clinical_width, weights):
        super().__init__()
        self.fusion = fusion
        self.encoder = convnext_tiny(weights=None)
        self.encoder.load_state_dict(weights)
        width = self.encoder.classifier[-1].in_features
        self.encoder.classifier[-1] = nn.Identity()
        self.classifier = nn.Linear(width + (clinical_width if fusion else 0), 1)

    def forward(self, rgb, measurements):
        value = self.encoder(rgb)
        if self.fusion:
            value = torch.cat((value, measurements), dim=1)
        return self.classifier(value).flatten()


def predict_logits(model, loader):
    model.eval()
    with torch.inference_mode():
        result = torch.cat([model(rgb.cuda(), clinical.cuda()).cpu()
                            for rgb, clinical, _ in loader]).numpy().astype(np.float64)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite held-out logits")
    return result


def fit(data, train, valid, mode, lr, epochs, tune, seed, weights, folder, signature):
    ids, x, y = data
    folder.mkdir(parents=True, exist_ok=True)
    output = folder / "predictions.npz"
    if output.exists():
        with np.load(output, allow_pickle=False) as z:
            if str(z["signature"]) != signature or not np.array_equal(z["ids"], ids[valid]):
                raise ValueError(f"Incompatible run in {folder}")
            return z["logits"], int(z["epoch"])
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    sd = x[train].std(0)
    normalized = ((x - x[train].mean(0)) / np.where(sd > 0, sd, 1)).astype("float32")
    train_loader = DataLoader(Tongues(ids, normalized, y, train, True), batch_size=8, shuffle=True,
                              generator=torch.Generator().manual_seed(seed), num_workers=0)
    valid_loader = DataLoader(Tongues(ids, normalized, y, valid, False), batch_size=8, num_workers=0)
    model = Model(mode == "fusion", x.shape[1], weights).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    best_loss, selected_epoch, best_logits = np.inf, 0, None
    checkpoint = folder / "resume.pt"
    history = []
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["signature"] != signature or state["seed"] != seed or state["lr"] != lr:
            raise ValueError(f"Checkpoint inputs changed: {folder}")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"])
        train_loader.generator.set_state(state["shuffle_rng"])
        history = state["history"]
        best_loss, selected_epoch = state["best_loss"], state["selected_epoch"]
        best_logits = state["best_logits"].numpy() if state["best_logits"] is not None else None
        del state
        print(f"RESUME {folder} after epoch {len(history)}", flush=True)
    elapsed = history[-1][-1] if history else 0.0
    started = time.perf_counter()
    print(f"START {folder} fitting={len(train)} held_out={len(valid)} lr={lr}", flush=True)
    with (folder / "epochs.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "training_log_loss", "inner_validation_log_loss", "elapsed_s"])
        writer.writerows(history)
        for epoch in range(len(history) + 1, epochs + 1):
            if tune and history and should_stop(len(history), selected_epoch):
                break
            model.train()
            total = torch.zeros((), device="cuda")
            for rgb, clinical, target in train_loader:
                opt.zero_grad(set_to_none=True)
                logits = model(rgb.cuda(), clinical.cuda())
                loss = nn.functional.binary_cross_entropy_with_logits(logits, target.cuda())
                loss.backward()
                opt.step()
                total += loss.detach() * len(target)
            train_loss = total.item() / len(train)
            if not np.isfinite(train_loss):
                raise ValueError("Nonfinite training loss")
            val_loss = None
            if tune:
                logits = predict_logits(model, valid_loader)
                val_loss = float(np.mean(np.logaddexp(0, logits) - y[valid] * logits))
                if val_loss < best_loss:
                    best_loss, selected_epoch, best_logits = val_loss, epoch, logits
            history.append([epoch, train_loss, val_loss, elapsed + time.perf_counter() - started])
            torch.save(dict(signature=signature, seed=seed, lr=lr, model=model.state_dict(),
                            optimizer=opt.state_dict(), cpu_rng=torch.get_rng_state(),
                            cuda_rng=torch.cuda.get_rng_state(), shuffle_rng=train_loader.generator.get_state(),
                            history=history, best_loss=best_loss, selected_epoch=selected_epoch,
                            best_logits=torch.from_numpy(best_logits) if best_logits is not None else None),
                       folder / "resume.tmp")
            os.replace(folder / "resume.tmp", checkpoint)
            writer.writerow(history[-1])
            f.flush()
            print(f"{folder} epoch {epoch} train={train_loss:.5f} validation={val_loss}", flush=True)
            if tune and should_stop(epoch, selected_epoch):
                break
    if not tune:
        best_logits, selected_epoch = predict_logits(model, valid_loader), epochs
        torch.save(model.state_dict(), folder / "model.tmp")
        os.replace(folder / "model.tmp", folder / "model.pt")
    np.savez_compressed(folder / "pred.tmp.npz", ids=ids[valid], logits=best_logits,
                        epoch=selected_epoch, signature=signature)
    os.replace(folder / "pred.tmp.npz", output)
    checkpoint.unlink(missing_ok=True)
    return best_logits, selected_epoch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("runs/neural"))
    p.add_argument("--unit", nargs=3, metavar=("REPEAT", "FOLD", "MODE"),
                   help="Run one outer split and input mode, including its nested fits.")
    args = p.parse_args()
    unit = None
    if args.unit:
        rep, fold, mode = args.unit
        if rep not in ("0","1","2") or fold not in ("0","1","2","3","4") or mode not in ("image","fusion"):
            p.error("Invalid repeat, fold, or input mode")
        unit = (int(rep), int(fold), mode)
    args.output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output / "worker.lock"), timeout=0):
        experiment(args.output, unit)


def experiment(output, unit):
    with WEIGHTS.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != WEIGHT_SHA:
            raise ValueError("Pretrained weight hash mismatch")
    weights = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.065)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    with np.load("private/cohort/folds.npz", allow_pickle=False) as z:
        ids, y, outer, inner = (z[k] for k in ("ids", "y", "outer", "inner"))
    raw = Path("private/Physiological_Indicators_and_Labels.csv")
    audit = json.loads(Path("private/cohort/audit.json").read_text())
    if hashlib.sha256(raw.read_bytes()).hexdigest() != audit["csv_file_sha256"]:
        raise ValueError("CSV changed after audit")
    with raw.open(encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: r["quesid"])
    if not np.array_equal(ids, [r["quesid"] for r in rows]):
        raise ValueError("Cohort order mismatch")
    data = ids, clinical_matrix(rows), y
    h = hashlib.sha256()
    for source in (Path(__file__), Path(__file__).with_name("clinical.py"), Path("protocol.md"),
                   Path("gpu-protocol.md"), Path("private/cohort/audit.json")):
        h.update(source.read_bytes())
    env = dict(torch=str(torch.__version__), torchvision=str(torchvision.__version__),
               cuda=torch.version.cuda, device=torch.cuda.get_device_name(),
               weights=WEIGHT_SHA, fingerprint=h.hexdigest())
    sig = hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()
    state = output / "environment.json"
    if state.exists() and json.loads(state.read_text()) != env:
        raise ValueError("Existing neural environment or protocol differs")
    state.write_text(json.dumps(env, indent=2))
    for r in range(3):
        for f in range(5):
            train, outer_test = np.flatnonzero(outer[r] != f), np.flatnonzero(outer[r] == f)
            seed = 20261208 + 100*r + 10*f
            for mode in ("image", "fusion"):
                if unit is not None and (r, f, mode) != unit:
                    continue
                folder = output / f"r{r:02d}-f{f}" / mode
                best_loss = np.inf
                for lr in RATES:
                    oof = np.full(len(y), np.nan)
                    chosen_epochs = []
                    for k in range(3):
                        split = inner[r, f]
                        tr = np.flatnonzero((split >= 0) & (split != k))
                        val = np.flatnonzero(split == k)
                        oof[val], ep = fit(data, tr, val, mode, lr, MAX_EPOCHS, True, seed+k,
                                           weights, folder / f"lr{lr}-inner{k}", sig)
                        chosen_epochs.append(ep)
                    if not np.isfinite(oof[train]).all():
                        raise ValueError("Incomplete inner validation scores")
                    loss = np.mean(np.logaddexp(0, oof[train]) - y[train]*oof[train])
                    if loss < best_loss:
                        best_loss, best_lr = float(loss), lr
                        best_epochs, best_inner = chosen_epochs, oof[train].copy()
                epochs = int(np.median(best_epochs))
                logits, _ = fit(data, train, outer_test, mode, best_lr, epochs, False,
                                seed+3, weights, folder / "refit", sig)
                summary = dict(rate=best_lr, epochs=epochs, inner_best_epochs=best_epochs,
                               inner_log_loss=best_loss, signature=sig)
                np.savez_compressed(folder / "heldout.tmp.npz", ids=ids[outer_test], y=y[outer_test],
                                    pred=torch.from_numpy(logits).sigmoid().numpy(), inner_ids=ids[train],
                                    inner_pred=torch.from_numpy(best_inner).sigmoid().numpy(),
                                    metadata=json.dumps(summary))
                os.replace(folder / "heldout.tmp.npz", folder / "heldout.npz")


if __name__ == "__main__":
    main()
