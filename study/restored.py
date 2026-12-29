"""Three-seed nested evaluation of the restored gated ConvNeXt training recipe."""

import argparse
import copy
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import PIL
import sklearn
import timm
import torch
import torch.nn.functional as F
import torchvision
from restored_inputs import (
    BASE,
    CACHE_SIZE,
    WEIGHT_SHA,
    WEIGHTS,
    digest,
    load_inputs,
    record,
    save_arrays,
)
from restored_rules import SEEDS, schedule, stop
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path("runs/restored")
BACKBONE = "convnext_tiny.in12k_ft_in1k"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class TongueDataset(Dataset):
    def __init__(self, images, positions, indicators, labels, size, train, recipe, offset=None):
        self.offset = offset if offset is not None else np.zeros(len(labels), dtype=np.float32)
        self.images = images
        self.positions = positions
        self.indicators = indicators
        self.labels = labels
        self.size = size
        self.train = train
        self.recipe = recipe

    def __len__(self) -> int:
        return len(self.positions)

    def __getitem__(self, item: int):
        position = int(self.positions[item])
        array = torch.from_numpy(np.asarray(self.images[position])).permute(2, 0, 1)
        image = array.float().div_(255.0)

        if self.train:
            if self.recipe == "modern":
                scale = float(np.random.uniform(0.70, 1.0))
                side = max(int(round(CACHE_SIZE * np.sqrt(scale))), self.size // 2)
                top = int(np.random.randint(0, CACHE_SIZE - side + 1))
                left = int(np.random.randint(0, CACHE_SIZE - side + 1))
                image = image[:, top : top + side, left : left + side]
                image = F.interpolate(
                    image.unsqueeze(0),
                    size=(self.size, self.size),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
                angle = float(np.random.uniform(-15.0, 15.0))
            else:
                image = F.interpolate(
                    image.unsqueeze(0),
                    size=(self.size, self.size),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze(0)
                angle = float(np.random.uniform(-4.0, 4.0))
            if np.random.rand() < 0.5:
                image = torch.flip(image, dims=[2])
            if abs(angle) > 1e-3:
                image = _rotate(image, angle)
        else:
            image = F.interpolate(
                image.unsqueeze(0),
                size=(self.size, self.size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)

        image = (image - MEAN) / STD

        if self.train and self.recipe == "modern" and np.random.rand() < 0.25:
            height = int(np.random.uniform(0.05, 0.20) * self.size)
            width = int(np.random.uniform(0.05, 0.20) * self.size)
            top = int(np.random.randint(0, self.size - height))
            left = int(np.random.randint(0, self.size - width))
            image[:, top : top + height, left : left + width] = 0.0

        return {
            "image": image,
            "indicators": torch.from_numpy(self.indicators[position]),
            "label": torch.tensor(int(self.labels[position]), dtype=torch.long),
            "offset": torch.tensor(float(self.offset[position]), dtype=torch.float32),
            "position": torch.tensor(position, dtype=torch.long),
        }


def _rotate(image: torch.Tensor, angle: float) -> torch.Tensor:
    radians = np.deg2rad(angle)
    matrix = torch.tensor(
        [[np.cos(radians), -np.sin(radians), 0.0], [np.sin(radians), np.cos(radians), 0.0]],
        dtype=torch.float32,
    ).unsqueeze(0)
    grid = F.affine_grid(matrix, [1, *image.shape], align_corners=False)
    return F.grid_sample(
        image.unsqueeze(0), grid, align_corners=False, padding_mode="zeros"
    ).squeeze(0)


class PretrainedFusionNet(nn.Module):
    def __init__(self):
        super().__init__()
        num_indicators, dropout, num_classes = 9, 0.2, 2
        self.backbone = timm.create_model(
            BACKBONE, pretrained=True, num_classes=0, pretrained_cfg_overlay={"file": str(WEIGHTS)}
        )
        width = self.backbone.num_features
        self.image_norm = nn.LayerNorm(width)
        self.indicator_embed = nn.Sequential(
            nn.Linear(num_indicators, 64),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(64, 64),
        )
        # Identity-anchored modulation: starts as a pure concatenation model and
        # only learns to let the indicators reweight image features if that helps.
        self.modulation = nn.Linear(64, width)
        nn.init.zeros_(self.modulation.weight)
        nn.init.zeros_(self.modulation.bias)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(width + 64, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def parameter_groups(self, backbone_lr: float, head_lr: float) -> list[dict]:
        backbone_ids = {id(p) for p in self.backbone.parameters()}
        rest = [p for p in self.parameters() if id(p) not in backbone_ids]
        return [
            {"params": list(self.backbone.parameters()), "lr": backbone_lr},
            {"params": rest, "lr": head_lr},
        ]

    def forward(self, image: torch.Tensor, indicators: torch.Tensor) -> torch.Tensor:
        features = self.image_norm(self.backbone(image))
        embedded = self.indicator_embed(indicators)
        features = features * (1.0 + torch.tanh(self.modulation(embedded)))
        return self.head(torch.cat([features, embedded], dim=1))


class MatchedImageNet(PretrainedFusionNet):
    """Retain the pretrained vision path and the 256-unit classifier only."""
    def __init__(self):
        super().__init__()
        del self.indicator_embed, self.modulation
        self.head[1] = nn.Linear(self.backbone.num_features, 256)

    def forward(self, image, indicators):
        return self.head(self.image_norm(self.backbone(image)))


class ExponentialMovingAverage:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for parameter in self.shadow.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for shadow, live in zip(self.shadow.state_dict().values(), model.state_dict().values()):
            if shadow.dtype.is_floating_point:
                shadow.mul_(self.decay).add_(live.detach(), alpha=1.0 - self.decay)
            else:
                shadow.copy_(live)


def seed_worker(worker_id):
    np.random.seed((torch.initial_seed() + worker_id) % (2**32))


def indicators(clinical, train):
    raw = clinical[:, :7]
    sd = raw[train].std(axis=0)
    scaled = (raw - raw[train].mean(axis=0)) / np.where(sd < 1e-8, 1.0, sd)
    female = clinical[:, 7]
    return np.column_stack((scaled, 1 - female, female)).astype(np.float32)


@torch.inference_mode()
def predict(model, loader, tta, positions):
    result = []
    seen = []
    for batch in loader:
        image = batch["image"].cuda(non_blocking=True)
        x = batch["indicators"].cuda(non_blocking=True)
        probs = []
        for v in [image, image.flip(3)] if tta else [image]:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(v, x).float()
            probs.append(torch.sigmoid(logits[:, 1] - logits[:, 0]))
        result.append(torch.stack(probs, dim=1).cpu())
        seen.append(batch["position"])
    np.testing.assert_array_equal(torch.cat(seen).numpy(), positions)
    return torch.cat(result).numpy()


def fit(folder, train, valid, seed, duration, signature, arm, inputs):
    ids, y, _, _, clinical, images = inputs
    folder.mkdir(exist_ok=True)
    output = folder / "predictions.npz"
    tuning = duration is None
    spec = dict(
        signature=signature,
        seed=seed,
        duration=duration,
        arm=arm,
        training_size=len(train),
        evaluation_size=len(valid),
    )
    if (folder / "spec.json").exists() and json.loads((folder / "spec.json").read_text()) != spec:
        raise ValueError("Existing fit configuration differs")
    record(folder / "spec.json", spec)
    if output.exists():
        with np.load(output) as z:
            if not np.array_equal(z["ids"], ids[valid]) or str(z["signature"]) != signature:
                raise ValueError("Incompatible cached predictions")
            return int(z["epoch"]), z["views"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda")
    matrix = np.zeros((len(y), 9), dtype=np.float32) if arm.startswith("image-") else indicators(clinical, train)

    def loader(idx, training):
        ds = TongueDataset(images, idx, matrix, y, 384, training, "modern")
        return DataLoader(
            ds,
            batch_size=16,
            shuffle=training,
            drop_last=training,
            num_workers=4,
            pin_memory=True,
            worker_init_fn=seed_worker,
        )

    fit_loader = loader(train, True)
    valid_loader = loader(valid, False)
    model = (MatchedImageNet() if arm.startswith("image-") else PretrainedFusionNet()).cuda()
    counts = np.bincount(y[train], minlength=2).astype(np.float64)
    weights = torch.tensor((counts.sum() / (2 * counts)) ** 0.9, dtype=torch.float32, device=device)
    optimizer = torch.optim.AdamW(model.parameter_groups(5e-5, 5e-4), weight_decay=0.05)
    ema = ExponentialMovingAverage(model, 0.999)
    checkpoint = folder / "resume.pt"
    history = []
    best_epoch = 0
    best_auc = -1.0
    best_views = None
    mixup_alpha, label_smoothing = 0.2, 0.05
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["spec"] != spec:
            raise ValueError("Resume configuration mismatch")
        model.load_state_dict(state["model"])
        ema.shadow.load_state_dict(state["ema"])
        optimizer.load_state_dict(state["optimizer"])
        history = state["history"]
        best_epoch, best_auc = state["epoch"], state["auc"]
        best_views = state["views"].numpy() if tuning else None
        torch.set_rng_state(state["cpu"])
        torch.cuda.set_rng_state(state["gpu"])
        algo, keys, pos, gauss, cached = state["numpy"]
        np.random.set_state((algo, np.array(keys, dtype=np.uint32), pos, gauss, cached))
        del state
        print("RESUME", folder, len(history), flush=True)
    else:
        print("START", folder, seed, flush=True)
    while len(history) < (duration or 100):
        if tuning and stop(len(history), best_epoch):
            break
        start = time.monotonic()
        epoch = len(history) + 1
        factor = schedule(epoch)
        for group, peak in zip(optimizer.param_groups, (5e-5, 5e-4)):
            group["lr"] = float(peak * factor)
        model.train()
        total = 0.0
        for batch in fit_loader:
            image = batch["image"].to(device, non_blocking=True)
            indicator = batch["indicators"].to(device, non_blocking=True)
            target = batch["label"].to(device, non_blocking=True)

            lam, permutation = 1.0, None
            if mixup_alpha > 0.0 and np.random.rand() < 0.5:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                permutation = torch.randperm(image.size(0), device=device)
                image = lam * image + (1.0 - lam) * image[permutation]
                indicator = lam * indicator + (1.0 - lam) * indicator[permutation]

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(image, indicator).float()

            loss = F.cross_entropy(logits, target, weight=weights, label_smoothing=label_smoothing)
            if permutation is not None:
                loss = lam * loss + (1.0 - lam) * F.cross_entropy(
                    logits, target[permutation], weight=weights, label_smoothing=label_smoothing
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            if ema is not None:
                ema.update(model)
            total += float(loss.item()) * image.size(0)

        training = total / (16 * len(fit_loader))
        if not np.isfinite(training):
            raise ValueError("Nonfinite loss")
        auc = ce = None
        if tuning:
            views = predict(ema.shadow, valid_loader, False, valid)
            auc = float(roc_auc_score(y[valid], views[:, 0]))
            ce = float(
                F.binary_cross_entropy(
                    torch.tensor(views[:, 0]).clamp(1e-6, 1 - 1e-6),
                    torch.tensor(y[valid], dtype=torch.float32),
                )
            )
            if auc > best_auc + 1e-6:
                best_epoch, best_auc, best_views = epoch, auc, views
        history.append(
            dict(
                epoch=epoch,
                train_loss=training,
                validation_auc=auc,
                validation_loss=ce,
                encoder_lr=optimizer.param_groups[0]["lr"],
                head_lr=optimizer.param_groups[1]["lr"],
                seconds=time.monotonic() - start,
            )
        )
        algo, keys, pos, gauss, cached = np.random.get_state()
        torch.save(
            dict(
                spec=spec,
                model=model.state_dict(),
                ema=ema.shadow.state_dict(),
                optimizer=optimizer.state_dict(),
                cpu=torch.get_rng_state(),
                gpu=torch.cuda.get_rng_state(),
                numpy=(algo, keys.tolist(), pos, gauss, cached),
                history=history,
                epoch=best_epoch,
                auc=best_auc,
                views=torch.from_numpy(best_views) if tuning else None,
            ),
            folder / "resume.tmp",
        )
        os.replace(folder / "resume.tmp", checkpoint)
        record(folder / "epochs.json", history)
        print(folder.name, epoch, training, auc, history[-1]["seconds"], flush=True)
    if not tuning:
        best_epoch = duration
        best_views = predict(ema.shadow, valid_loader, True, valid)
        torch.save(ema.shadow.state_dict(), folder / "model.tmp")
        os.replace(folder / "model.tmp", folder / "model.pt")
    if not np.isfinite(best_views).all():
        raise ValueError("Invalid predictions")
    record(folder / "epochs.json", history)
    save_arrays(output, ids=ids[valid], views=best_views, epoch=best_epoch, signature=signature)
    checkpoint.unlink(missing_ok=True)
    return best_epoch, best_views


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=list(SEEDS))
    parser.add_argument("repeat", type=int, choices=range(3))
    parser.add_argument("fold", type=int, choices=range(5))
    parser.add_argument("--image-only", action="store_true")
    args = parser.parse_args()
    arm, r, f = args.arm, args.repeat, args.fold
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(0.065)
    torch.backends.cudnn.benchmark = False
    inputs = load_inputs()
    root = Path("runs/matched-image") if args.image_only else ROOT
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
                "study/restored.py",
                "study/restored_inputs.py",
                "study/restored_rules.py",
                "reports/cohort-audit.json",
            ]
        },
    )
    if args.image_only:
        env["modality"] = "image-only"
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
    if args.image_only:
        arm = "image-" + arm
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
