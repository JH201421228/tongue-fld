"""Check the restored nested study and export aggregate records only."""

from collections import defaultdict
from pathlib import Path
import hashlib, json, re
import numpy as np
from ledger import (
    IDS,
    Y,
    OUTER,
    INNER,
    RUNS,
    REPORTS,
    aligned,
    attempts,
    digest,
    metrics,
    save,
    table,
)
from restored_rules import SEEDS, schedule, stop


def selected(rows, complete):
    best, score = 0, -1.0
    for i, row in enumerate(rows, 1):
        if stop(i - 1, best):
            raise ValueError("History extends beyond stopping criterion")
        if not 0 <= row["validation_auc"] <= 1:
            raise ValueError("Invalid AUROC")
        if row["validation_auc"] > score + 1e-6:
            best, score = i, row["validation_auc"]
    if complete and not stop(len(rows), best):
        raise ValueError("Incomplete selection history")
    return best


def main(grey=False):
    predictions = defaultdict(dict)
    experiment = "grey-fusion" if grey else "restored"
    src = RUNS / experiment
    output = REPORTS / experiment
    output.mkdir(parents=True, exist_ok=True)
    scores, histories, specs, hashes = [], [], {}, {}
    pooled = defaultdict(list)
    units = 0
    events = []
    if (src / "events.tsv").exists():
        for line in (src / "events.tsv").read_text().splitlines():
            if not re.fullmatch(
                r"[0-9TZ:-]+\t[a-f0-9]{40}\t(queue|(?:first|second|third)/r0[0-2]-f[0-4])\t(start|wait|failed|complete|exit|disk-low)\t[0-9-]+\t[0-9-]+",
                line,
            ):
                raise ValueError("Unrecognised queue event")
            events.append(
                dict(
                    zip(
                        ["utc", "commit", "unit", "event", "attempt", "device_index"],
                        line.split("\t"),
                    )
                )
            )
    table(output / "events.csv", events)
    attempts(src / "logs", output)
    for unit in sorted(src.glob("*/r??-f?")):
        arm, tag = unit.parent.name, unit.name
        r, f = int(tag[1:3]), int(tag[-1])
        test = OUTER[r] == f
        key = arm + "/" + tag
        env = json.loads((unit / "environment.json").read_text())
        if grey:
            if env.get("modality") != "grey-fusion" or env["greyscale"]["source"] != env["cache"]["sha256"]:
                raise ValueError("Invalid greyscale provenance")
            if env["greyscale"]["conversion"] != env["sources"]["study/grey_inputs.py"]:
                raise ValueError("Conversion code differs from manifest")
            for name, sha in env["sources"].items():
                path = Path(name)
                if (path.is_absolute() or ".." in path.parts or
                        hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != sha):
                    raise ValueError("Code or split manifest mismatch")
            rgb = json.loads((RUNS / "restored" / arm / tag / "environment.json").read_text())
            for field in ("cache", "backbone", "weights", "torch", "timm", "numpy", "sklearn"):
                if env[field] != rgb[field]:
                    raise ValueError("RGB comparison differs in " + field)
        signature = hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()
        specs[key] = env
        for spec in sorted(unit.glob("*/spec.json")):
            fit = spec.parent
            config = json.loads(spec.read_text())
            if config["signature"] != signature:
                raise ValueError("Changed GPU environment")
            if config["seed"] != SEEDS[arm] or config["arm"] != ("grey-" if grey else "") + arm:
                raise ValueError("Seed mismatch")
            is_inner = fit.name.startswith("inner")
            expected = INNER[r, f] == int(fit.name[-1]) if is_inner else test
            if config["evaluation_size"] != int(expected.sum()) or config["training_size"] != int(
                (~(test | expected)).sum()
            ):
                raise ValueError("Partition size mismatch")
            specs[key + "/" + fit.name] = config
            rows = []
            if (fit / "epochs.json").exists():
                rows = json.loads((fit / "epochs.json").read_text())
                for i, row in enumerate(rows, 1):
                    if row["epoch"] != i:
                        raise ValueError("Epoch history gap")
                    np.testing.assert_allclose(
                        [row["encoder_lr"], row["head_lr"]],
                        np.array([5e-5, 5e-4]) * schedule(i),
                        rtol=1e-10,
                    )
                    if not np.isfinite(row["train_loss"]):
                        raise ValueError("Invalid training loss")
                    if not is_inner and (
                        row["validation_auc"] is not None or row["validation_loss"] is not None
                    ):
                        raise ValueError("Outer label monitoring")
                    histories.append(dict(unit=key, fit=fit.name, **row))
                if is_inner:
                    selected(rows, False)
            if (fit / "predictions.npz").exists():
                with np.load(fit / "predictions.npz") as z:
                    valid = (
                        INNER[r, f] == int(fit.name[-1]) if fit.name.startswith("inner") else test
                    )
                    np.testing.assert_array_equal(z["ids"], IDS[valid])
                    if str(z["signature"]) != signature:
                        raise ValueError("Changed model signature")
                    config["chosen_epoch"] = int(z["epoch"])
                    if not rows:
                        raise ValueError("Missing history for completed fit")
                    v = z["views"]
                    if (
                        v.shape != (int(valid.sum()), 1 if is_inner else 2)
                        or not ((v >= 0) & (v <= 1)).all()
                    ):
                        raise ValueError("Unexpected probability array")
                    if is_inner:
                        optimum = selected(rows, True)
                        np.testing.assert_allclose(
                            metrics(Y[valid], v[:, 0])["auroc"],
                            rows[optimum - 1]["validation_auc"],
                            atol=1e-10,
                        )
                    else:
                        optimum = config["duration"]
                        if len(rows) != optimum:
                            raise ValueError("Incomplete refit history")
                    if config["chosen_epoch"] != optimum:
                        raise ValueError("Selected epoch differs from history")
        for file in sorted(unit.rglob("*")):
            if file.suffix in (".npz", ".pt") and file.name != "resume.pt":
                hashes[file.relative_to(src).as_posix()] = digest(file)
        if not (unit / "heldout.npz").exists():
            continue
        with np.load(unit / "heldout.npz") as z, np.load(RUNS / "primary" / (tag + ".npz")) as tree:
            aligned(z, test)
            aligned(tree, test)
            views = z["views"]
            if str(z["signature"]) != signature:
                raise ValueError("Invalid outer signature")
            chosen = [specs[f"{key}/inner{k}"]["chosen_epoch"] for k in range(3)]
            np.testing.assert_array_equal(z["epochs"], chosen)
            refit_dir = unit / "refit0"
            if (
                specs[key + "/refit0"]["chosen_epoch"] != np.median(chosen)
                or not (refit_dir / "model.pt").exists()
            ):
                raise ValueError("Refit duration or final weights missing")
            with np.load(refit_dir / "predictions.npz") as refit:
                np.testing.assert_array_equal(refit["views"], views)
            inner = np.full(len(Y), np.nan)
            for k in range(3):
                with np.load(unit / f"inner{k}/predictions.npz") as inner_fit:
                    inner[INNER[r, f] == k] = inner_fit["views"][:, 0]
            np.testing.assert_array_equal(z["inner_pred"], inner[~test])
            np.testing.assert_array_equal(z["pred"], views.mean(1))
            predictions[r, f][arm] = z["pred"].astype(float)
            units += 1
    for (r, f), values in sorted(predictions.items()):
        test = OUTER[r] == f
        if len(values) == 3 and grey:
            values["grey_fusion"] = np.mean([values[k] for k in SEEDS], axis=0)
        elif len(values) == 3:
            with np.load(RUNS / "primary" / f"r{r:02d}-f{f}.npz") as tree:
                aligned(tree, test)
                values["tree"] = tree["clinical_image"]
            values["fusion"] = np.mean([values[k] for k in SEEDS], axis=0)
            values["ensemble"] = (values["fusion"] + values["tree"]) / 2
        for model, p in sorted(values.items()):
            scores.append(dict(repeat=r, fold=f, model=model, **metrics(Y[test], p)))
            pooled[r, model].append((np.flatnonzero(test), Y[test], p))
    repeats = []
    for (r, model), parts in sorted(pooled.items()):
        if len(parts) == 5:
            idx, labels, p = [np.concatenate(block) for block in zip(*parts)]
            np.testing.assert_array_equal(np.sort(idx), np.arange(len(Y)))
            repeats.append(dict(repeat=r, model=model, **metrics(labels, p)))
    table(output / "fold-metrics.csv", scores)
    table(output / "repeat-metrics.csv", repeats)
    table(output / "epoch-history.csv", histories)
    save(output / "fits.json", specs)
    save(output / "private-artifact-sha256.json", hashes)
    progress = dict(
        seed_units=units,
        completed_fits=sum("chosen_epoch" in v for v in specs.values()),
        epochs=len(histories),
        final_models=len(list(src.glob("*/*/refit0/model.pt"))),
        planned_fits=180,
        planned_seed_units=45,
    )
    if units == 45:
        if (
            progress["completed_fits"] != 180
            or progress["final_models"] != 45
            or len(repeats) != (12 if grey else 18)
        ):
            raise ValueError("Incomplete archive")
        summary = {}
        for model in ([*SEEDS, "grey_fusion"] if grey else [*SEEDS, "tree", "fusion", "ensemble"]):
            rows = [row for row in repeats if row["model"] == model]
            summary[model] = {k: float(np.mean([v[k] for v in rows])) for k in ("auroc", "brier")}
        if not grey:
            summary["paired_gain"] = {
                key: summary["ensemble"]["auroc"] - summary[key]["auroc"] for key in ("fusion", "tree")
            }
        save(output / "summary.json", summary)
    save(output / "progress.json", progress)
    print(progress)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--grey", action="store_true")
    main(parser.parse_args().grey)
