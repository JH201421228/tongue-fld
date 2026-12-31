"""Rebuild the training-cost summary from public epoch logs and layer dimensions.

Run with --check-private to compare all recorded epochs and every final state
dictionary against the private training artifacts without unpickling weights.
"""
import argparse
import csv
import json
import math
import pickletools
import re
import statistics
import zipfile
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
LOGS = {
    "restored": "restored/epoch-history.csv",
    "grey-fusion": "grey-fusion/epoch-history.csv",
    "matched-image": "review/matched-image/epochs.csv",
    "matched-clinical": "review/matched-clinical/epochs.csv",
}


def parameter_counts():
    # ConvNeXt-Tiny with no ImageNet classification layer. Count trainable
    # scalars, including bias, affine layer normalisation and layer scale.
    def linear(a, b):
        return (a + 1) * b

    stem = 96 * (3 * 4 * 4 + 1) + 2 * 96
    down = sum(2*c + (4*c + 1)*2*c for c in (96, 192, 384))
    stages = 0
    for c, blocks in zip((96, 192, 384, 768), (3, 3, 9, 3)):
        depthwise = (7*7 + 1) * c
        stages += blocks * (depthwise + 2*c + linear(c, 4*c) + linear(4*c, c) + c)
    backbone = stem + down + stages + 2*768
    image = backbone + 2*768  # additional normalisation in PretrainedFusionNet
    clinical = linear(9, 64) + linear(64, 64)
    fusion = image + clinical + linear(64, 768) + linear(832, 256) + linear(256, 2)
    return {"restored": fusion, "grey-fusion": fusion,
            "matched-image": image + linear(768, 256) + linear(256, 2),
            "matched-clinical": clinical + linear(64, 256) + linear(256, 2)}


def state_count(path):
    # All four final state dictionaries have one distinct float32 storage
    # per parameter tensor and no running-statistic buffers.
    with zipfile.ZipFile(path) as z:
        meta = z.read(next(k for k in z.namelist() if k.endswith("/data.pkl")))
        strings = [v for op, v, _ in pickletools.genops(meta)
                   if op.name in ("GLOBAL", "BINUNICODE", "SHORT_BINUNICODE")]
        entries = [f for f in z.infolist() if re.fullmatch(r".*/data/\d+", f.filename)]
        keys = [s for s in strings if s.endswith((".weight", ".bias", ".gamma"))]
        if ({s for s in strings if s.endswith("Storage")} != {"torch FloatStorage"}
                or len(keys) != len(entries) or not keys or any(e.file_size % 4 for e in entries)):
            raise ValueError(f"Unexpected tensor layout in {path.name}")
        return sum(e.file_size // 4 for e in entries)


def summarise(check_private=False):
    rows = []
    for arm, log in LOGS.items():
        nparams = parameter_counts()[arm]
        fits = defaultdict(dict)
        with (BASE / "reports" / log).open(encoding="utf-8-sig") as fp:
            for item in csv.DictReader(fp):
                key = (item["unit"] + "/" + item["fit"] if "fit" in item
                       else item["unit"].removeprefix(arm + "/"))
                ep, sec = int(item["epoch"]), float(item["seconds"])
                if ep in fits[key] or not math.isfinite(sec) or sec <= 0:
                    raise ValueError("Duplicate epoch or invalid duration")
                fits[key][ep] = sec
        required = {f"{seed}/r{r:02d}-f{f}/{stage}" for seed in ("first", "second", "third")
                    for r in range(3) for f in range(5)
                    for stage in ("inner0", "inner1", "inner2", "refit0")}
        if set(fits) != required:
            raise ValueError(f"Fit coverage mismatch for {arm}")
        for key, times in fits.items():
            if sorted(times) != list(range(1, len(times)+1)):
                raise ValueError(f"Missing epochs in {key}")
            if check_private:
                folder = BASE / "runs" / arm / key
                data = json.loads((folder / "epochs.json").read_text())
                if ([v["epoch"] for v in data] != sorted(times) or
                        any(times[v["epoch"]] != v["seconds"] for v in data)):
                    raise ValueError(f"Private log mismatch in {key}")
                if key.endswith("refit0") and state_count(folder / "model.pt") != nparams:
                    raise ValueError(f"State size mismatch in {key}")
        inner = [math.fsum(v.values()) for k, v in fits.items() if not k.endswith("refit0")]
        refit = [math.fsum(v.values()) for k, v in fits.items() if k.endswith("refit0")]
        rows.append([arm, nparams, len(inner), len(refit), sum(map(len, fits.values())),
                     f"{statistics.median(inner):.4f}", f"{statistics.median(refit):.4f}",
                     f"{math.fsum(inner + refit) / 3600:.6f}"])
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-private", action="store_true")
    args = parser.parse_args()
    output = BASE / "reports/review/neural-training-cost.csv"
    results = summarise(args.check_private)
    with output.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model", "parameters", "inner_fits", "refits", "epochs",
                         "median_inner_seconds", "median_refit_seconds", "total_epoch_hours"])
        writer.writerows(results)
    print(output.name, "verified", len(results), "models")
