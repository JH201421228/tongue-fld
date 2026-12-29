"""Rebuild study folds from class-ordered schedules, without publishing row IDs."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

FIELDS = ("repeat", "outer_test", "stratum", "n", "folds")
ROOT = Path(__file__).resolve().parent.parent
SCHEDULE = ROOT / "reports" / "splits" / "assignments.csv"
AUDIT = ROOT / "reports" / "cohort-audit.json"


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def fingerprint(arr):
    return hashlib.sha256(
        np.ascontiguousarray(arr, dtype=np.int8).tobytes()
    ).hexdigest()


def verify(audit, outer, inner):
    n = audit["n"]
    require(outer.shape == (10, n) and inner.shape == (10, 5, n), "shape")
    require(np.all((outer >= 0) & (outer < 5)), "outer range")
    for f in range(5):
        require(np.array_equal(inner[:, f] == -1, outer == f), "test leakage")
    require(np.all((inner >= -1) & (inner < 3)), "inner range")
    for key, arr in (("outer", outer), ("inner", inner)):
        require(fingerprint(arr) == audit[key + "_sha256"], key + " fingerprint")


def encode(y, outer, inner, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="ascii") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(FIELDS)
        for r in range(10):
            for f in range(-1, 5):
                row = outer[r] if f == -1 else inner[r, f]
                for c in (0, 1):
                    vals = row[(y == c) & (outer[r] != f)]
                    w.writerow([r, f, c, len(vals), "F" + "".join(map(str, vals))])


def read_schedule(path, audit):
    mapping = {}
    with path.open(encoding="ascii", newline="") as fp:
        reader = csv.DictReader(fp)
        require(tuple(reader.fieldnames) == FIELDS, "schedule header")
        for row in reader:
            r, f, c, n = (int(row[k]) for k in FIELDS[:4])
            text = row["folds"]
            require(
                0 <= r < 10
                and -1 <= f < 5
                and c in (0, 1)
                and (r, f, c) not in mapping,
                "key",
            )
            require(text.startswith("F") and len(text) == n + 1, "length")
            vals = (
                np.frombuffer(text[1:].encode("ascii"), dtype=np.uint8).astype(int) - 48
            )
            k = 5 if f == -1 else 3
            require(np.all((0 <= vals) & (vals < k)), "bad fold")
            counts = np.bincount(vals, minlength=k)
            require(counts.max() - counts.min() <= 1, "stratification")
            mapping[r, f, c] = vals
    require(len(mapping) == 120, "incomplete schedule")
    for r in range(10):
        for c, field in enumerate(("negative", "positive")):
            v = mapping[r, -1, c]
            require(len(v) == audit[field], "stratum count")
            for f in range(5):
                require(
                    len(mapping[r, f, c]) == np.count_nonzero(v != f), "inner count"
                )
    return mapping


def decode(mapping, y):
    outer = np.full((10, len(y)), -1, dtype=np.int8)
    inner = np.full((10, 5, len(y)), -1, dtype=np.int8)
    for r in range(10):
        for c in (0, 1):
            outer[r, y == c] = mapping[r, -1, c]
            for f in range(5):
                inner[r, f, (y == c) & (outer[r] != f)] = mapping[r, f, c]
    return outer, inner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv", type=Path, help="Original release CSV for exact verification"
    )
    parser.add_argument(
        "--export-from",
        type=Path,
        help="Build the public schedule from verified private folds",
    )
    parser.add_argument("--schedule", type=Path, default=SCHEDULE)
    parser.add_argument(
        "--output",
        type=Path,
        help="Optional private NPZ containing only outer and inner",
    )
    args = parser.parse_args()
    audit = json.loads(AUDIT.read_text())
    if args.export_from:
        with np.load(args.export_from, allow_pickle=False) as z:
            y, outer, inner = z["y"], z["outer"], z["inner"]
        verify(audit, outer, inner)
        encode(y, outer, inner, args.schedule)
    matrix = read_schedule(args.schedule, audit)
    print("Verified 120 class streams for 10 outer and 50 inner partitions.")
    if args.csv:
        raw = args.csv.read_bytes().replace(b"\r\n", b"\n")
        require(
            hashlib.sha256(raw).hexdigest() == audit["csv_lf_sha256"],
            "release CSV mismatch",
        )
        with args.csv.open(newline="", encoding="utf-8-sig") as f:
            records = sorted(csv.DictReader(f), key=lambda r: r["quesid"])
        y = np.array([{"_0": 0, "_1": 1}[r["FLD"]] for r in records])
    elif not args.export_from:
        if args.output:
            parser.error("Provide --csv before writing private arrays")
        return
    outer, inner = decode(matrix, y)
    verify(audit, outer, inner)
    for name, arr in (("outer", outer), ("inner", inner)):
        print(name, arr.shape, fingerprint(arr))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as fp:
            np.savez_compressed(fp, outer=outer, inner=inner)


if __name__ == "__main__":
    main()
