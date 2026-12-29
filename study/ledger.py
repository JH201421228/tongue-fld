"""Create aggregate-only records from saved studies. No participant rows enter reports."""

import argparse
import csv
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold

RUNS = Path("runs")
REPORTS = Path("reports")
with np.load("private/cohort/folds.npz", allow_pickle=False) as cohort:
    IDS, Y, OUTER, INNER = (cohort[key] for key in ("ids", "y", "outer", "inner"))
audit = json.loads((REPORTS / "cohort-audit.json").read_text())
for key, values in (("outer", OUTER), ("inner", INNER)):
    if hashlib.sha256(values.tobytes()).hexdigest() != audit[key + "_sha256"]:
        raise ValueError("Cohort partition mismatch")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(
        json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temp, path)


def table(path, rows):
    if not rows:
        return
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp, path)


def aligned(z, test):
    for name, values in (("ids", IDS[test]), ("y", Y[test]), ("inner_ids", IDS[~test])):
        np.testing.assert_array_equal(z[name], values)


def metrics(y, p):
    return dict(
        n=len(y),
        positives=int(y.sum()),
        auroc=float(roc_auc_score(y, p)),
        brier=float(brier_score_loss(y, p)),
    )


def attempts(folder, output):
    rows = []
    for log in sorted(folder.glob("*.log")):
        if not re.fullmatch(r"[a-z0-9-]+\.log", log.name):
            raise ValueError("Unexpected log name")
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
        for line in lines:
            if line.startswith(("RESUME ", "START ", "COMPLETE ")):
                if not re.fullmatch(r"[A-Za-z0-9 ./_=,\[\]-]+", line):
                    raise ValueError("Unexpected attempt record")
                rows.append(dict(log=log.name, event=line))
        errors = [line.split(":")[0] for line in lines if re.match(r"^[a-zA-Z.]+Error:", line)]
        for error in errors:
            rows.append(dict(log=log.name, event=error))
    table(output / "attempts.csv", rows)


def baseline():
    output = REPORTS / "baseline"
    output.mkdir(parents=True, exist_ok=True)
    archived = RUNS / "baseline-log"
    if archived.exists():
        attempts(archived / "worker-logs", output)
        queue = (archived / "b200-queue.log").read_text()
        public = re.sub(r"GPU-[0-9a-f-]{36}", "shared-device", queue)
        if "GPU-" in public or not re.fullmatch(r"[0-9A-Za-z %,.:+()/_=\n-]+", public):
            raise ValueError("Check queue for unexpected identifiers")
        (output / "queue.txt").write_text(public)
    selection, hashes, epochs, performance = {}, {}, [], []
    for r, part in enumerate(OUTER):
        for f in range(5):
            tag = f"r{r:02}-f{f}"
            test = part == f
            path = RUNS / "primary" / (tag + ".npz")
            with np.load(path) as z:
                aligned(z, test)
                selection[tag] = json.loads(str(z["metadata"]))
                for model, settings in selection[tag].items():
                    if isinstance(settings, dict):
                        performance.append(
                            dict(unit=tag, model=model, **metrics(Y[test], z[model]))
                        )
            for file in (path, path.with_suffix(".tree.txt")):
                hashes[file.relative_to(RUNS).as_posix()] = digest(file)
            if r >= 3:
                continue
            for mode in ("fusion", "image"):
                unit = RUNS / "neural" / tag / mode
                with np.load(unit / "heldout.npz") as z:
                    aligned(z, test)
                    selection[f"{tag}/{mode}"] = json.loads(str(z["metadata"]))
                    performance.append(
                        dict(unit=tag, model=mode + "_network", **metrics(Y[test], z["pred"]))
                    )
                for file in sorted(unit.rglob("*")):
                    if not file.is_file():
                        continue
                    hashes[file.relative_to(RUNS).as_posix()] = digest(file)
                    if file.name == "epochs.csv":
                        fit = file.parent.name
                        with file.open(newline="") as source:
                            rows = list(csv.DictReader(source))
                        with np.load(file.parent / "predictions.npz") as result:
                            chosen = int(result["epoch"])
                        k = 3 if fit == "refit" else int(fit[-1])
                        if fit == "refit":
                            expected = selection[f"{tag}/{mode}"]["epochs"]
                        else:
                            expected = 1 + np.argmin(
                                [float(row["inner_validation_log_loss"]) for row in rows]
                            )
                        if chosen != expected:
                            raise ValueError("Epoch mismatch")
                        for row in rows:
                            epochs.append(
                                dict(
                                    unit=tag,
                                    mode=mode,
                                    fit=fit,
                                    seed=20261208 + 100 * r + 10 * f + k,
                                    chosen=int(int(row["epoch"]) == chosen),
                                    **row,
                                )
                            )
    if len({(row["unit"], row["mode"], row["fit"]) for row in epochs}) != 210:
        raise ValueError("Incomplete neural history")
    table(output / "epoch-history.csv", epochs)
    table(output / "fold-metrics.csv", performance)
    save(output / "selection.json", selection)
    save(output / "private-artifact-sha256.json", hashes)
    for group in ("primary-summary", "tabular-summary", "ensemble-summary", "inference"):
        (output / group).mkdir(exist_ok=True)
        for file in (RUNS / group).glob("*.csv"):
            shutil.copyfile(file, output / group / file.name)
    for file in (RUNS / "paper").iterdir():
        if file.name == "diagnostics.json" or file.name.endswith(("-rows.tex", ".csv")):
            expected = output / file.name
            if (
                expected.exists()
                and file.read_bytes().splitlines() != expected.read_bytes().splitlines()
            ):
                raise ValueError(f"Rebuilt baseline differs: {file.name}")
            shutil.copyfile(file, expected)
    print("Recorded 50 tabular folds and 210 neural fits")


def extension():
    src = RUNS / "extension"
    output = REPORTS / "extension"
    output.mkdir(parents=True, exist_ok=True)
    scores, histories, specs, hashes = [], [], {}, {}
    pooled = defaultdict(list)
    units = 0
    events = []
    if (src / "events.tsv").exists():
        for line in (src / "events.tsv").read_text().splitlines():
            if not re.fullmatch(
                r"[0-9TZ:-]+\t[a-f0-9]{40}\t(queue|(?:gated|full|linear)/r0[0-2]-f[0-4])\t(start|wait|failed|complete)\t[0-9-]+\t[0-9-]+",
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
        signature = hashlib.sha256(json.dumps(env, sort_keys=True).encode()).hexdigest()
        specs[key] = env
        for spec in sorted(unit.glob("*/spec.json")):
            fit = spec.parent
            config = json.loads(spec.read_text())
            if config["signature"] != signature:
                raise ValueError("Changed GPU environment")
            specs[key + "/" + fit.name] = config
            rows = []
            if (fit / "epochs.json").exists():
                rows = json.loads((fit / "epochs.json").read_text())
                for i, row in enumerate(rows, 1):
                    if row["epoch"] != i:
                        raise ValueError("Epoch history gap")
                    histories.append(dict(unit=key, fit=fit.name, **row))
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
                    if fit.name.startswith("inner"):
                        optimum = 1 + np.argmin([row["validation_loss"] for row in rows])
                        if not 50 <= len(rows) <= 100 or (
                            len(rows) < 100 and len(rows) - optimum < 15
                        ):
                            raise ValueError("Check stopping rule or refresh the snapshot")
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
            for index, view in enumerate(views):
                if specs[f"{key}/refit{index}"]["duration"] != np.median(chosen):
                    raise ValueError("Unexpected refit duration")
                with np.load(unit / f"refit{index}/predictions.npz") as refit:
                    np.testing.assert_array_equal(refit["views"], view)
            np.testing.assert_allclose(z["pred"], views.mean(axis=(0, 2)))
            if views.shape != (3 if arm == "gated" else 1, int(test.sum()), 2):
                raise ValueError("Unexpected prediction shape")
            values = {
                "tree": tree["clinical_image"],
                "seed0_single": views[0, :, 0],
                "fusion": z["pred"],
                "ensemble": (z["pred"] + tree["clinical_image"]) / 2,
            }
            for j, view in enumerate(views):
                values[f"seed{j}_tta"] = view.mean(axis=1)
            for model, pred in values.items():
                scores.append(
                    dict(arm=arm, repeat=r, fold=f, model=model, **metrics(Y[test], pred))
                )
                pooled[arm, r, model].append((np.flatnonzero(test), Y[test], pred))
        units += 1
    cpu = RUNS / "controls"
    controls = {}
    lookup = {name: i for i, name in enumerate(IDS)}
    for file in sorted(cpu.glob("*-f?.npz")):
        name, fold = file.stem.rsplit("-f", 1)
        with np.load(file) as z:
            idx = np.array([lookup[k] for k in z["ids"]])
            if name.startswith("perm"):
                seed = 2026121600 + int(name[4:6]) * 10
                labels = np.random.default_rng(seed).permutation(Y)
                cv = StratifiedKFold(5, shuffle=True, random_state=seed)
                valid = list(cv.split(labels, labels))[int(fold)][1]
                np.testing.assert_array_equal(idx, valid)
                np.testing.assert_array_equal(z["y"], labels[idx])
            else:
                np.testing.assert_array_equal(idx, np.flatnonzero(OUTER[0] == int(fold)))
                np.testing.assert_array_equal(Y[idx], z["y"])
            values = metrics(z["y"], z["pred"])
            controls[file.stem] = dict(
                json.loads(str(z["metadata"])), signature=str(z["signature"])
            )
            np.testing.assert_allclose(values["auroc"], controls[file.stem]["auc"])
            scores.append(dict(arm="cpu", repeat=0, fold=int(fold), model=name, **values))
            pooled["cpu", 0, name].append((idx, z["y"], z["pred"]))
            hashes["controls/" + file.name] = digest(file)
    repeats = []
    for (arm, r, model), parts in sorted(pooled.items()):
        if len(parts) == 5:
            indices, labels, pred = [np.concatenate(block) for block in zip(*parts)]
            np.testing.assert_array_equal(np.sort(indices), np.arange(len(Y)))
            repeats.append(dict(arm=arm, repeat=r, model=model, **metrics(labels, pred)))
    table(output / "fold-metrics.csv", scores)
    table(output / "repeat-metrics.csv", repeats)
    table(output / "epoch-history.csv", histories)
    save(output / "fits.json", specs)
    save(output / "controls.json", controls)
    save(output / "private-artifact-sha256.json", hashes)
    progress = dict(
        gpu_outer_units=units,
        gpu_fits=sum("chosen_epoch" in v for v in specs.values()),
        gpu_epochs=len(histories),
        cpu_fold_results=len(controls),
    )
    log = cpu / "stdout.log"
    if log.exists():
        counts = re.findall(r"^features (\d+)$", log.read_text(), re.M)
        progress["cpu_images"] = (
            len(IDS) if (cpu / "features.npz").exists() else int(counts[-1]) if counts else 0
        )
    if units == 25 and len(controls) == 125:
        if progress["gpu_fits"] != 130 or len(list(src.glob("*/*/refit*/model.pt"))) != 55:
            raise ValueError("Incomplete archive")
        summary = {}
        for model in ("tree", "fusion", "ensemble", "seed0_single", "seed0_tta"):
            rows = [row for row in repeats if row["arm"] == "gated" and row["model"] == model]
            summary[model] = {
                k: float(np.mean([row[k] for row in rows])) for k in ("auroc", "brier")
            }
        summary["paired_gain"] = {
            key: summary["ensemble"]["auroc"] - summary[key]["auroc"] for key in ("tree", "fusion")
        }
        summary["controls"] = {row["model"]: row["auroc"] for row in repeats if row["arm"] == "cpu"}
        summary["matched_ablation"] = {
            row["arm"]: row["auroc"]
            for row in repeats
            if row["repeat"] == 0 and row["model"] == "seed0_tta"
        }
        summary["permutation_mean"] = {
            key: float(np.mean([summary["controls"][f"perm{i:02}-{key}"] for i in range(10)]))
            for key in ("clinical", "combined")
        }
        save(output / "summary.json", summary)
    save(output / "progress.json", progress)
    print(progress)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    args = parser.parse_args()
    if args.baseline:
        baseline()
    extension()
