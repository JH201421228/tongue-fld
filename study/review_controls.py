"""Nested CPU sensitivity analyses. Run from the study root."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import cv2
from threadpoolctl import threadpool_limits
import controls as c
from clinical import clinical_matrix
from prepare import digest

OUT = Path("runs/review")
REPORT = Path("reports/review")


def cohort():
    audit = json.loads(Path("reports/cohort-audit.json").read_text())
    source = Path("private/Physiological_Indicators_and_Labels.csv")
    if hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != audit["csv_lf_sha256"]:
        raise ValueError("CSV changed")
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda row: row["quesid"])
    with np.load("private/cohort/folds.npz") as z:
        ids, y, groups, outer, inner = (z[k] for k in ("ids", "y", "groups", "outer", "inner"))
    for key, values in (("inner", inner), ("outer", outer)):
        if hashlib.sha256(values.tobytes()).hexdigest() != audit[key + "_sha256"]:
            raise ValueError("Split changed")
    if (not np.array_equal(ids, [row["quesid"] for row in rows])
            or not np.array_equal(y, [int(row["FLD"][-1]) for row in rows])
            or len(np.unique(groups)) != len(y)):
        raise ValueError("Cohort changed")
    return ids, y, outer, inner, clinical_matrix(rows), audit


def blocks(n, k):
    return np.repeat(np.arange(k), [len(x) for x in np.array_split(np.arange(n), k)])


def main(mode):
    cv2.setNumThreads(1)
    ids, y, outer, inner, clinical, audit = cohort()
    files = ["extension.md", "study/controls.py", "study/fit_primary.py", "study/clinical.py",
             "study/descriptors.py", "study/prepare.py", "study/descriptors.json", "reports/cohort-audit.json"]
    sig = hashlib.sha256("".join(digest(Path(f)) for f in files).encode()).hexdigest()
    if mode != "metadata":
        data = c.features(ids, audit, sig)
    else:
        with np.load(OUT / "metadata.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids)
            meta = z["x"]
        sig += digest(OUT / "metadata.npz")
    sig = hashlib.sha256((sig + digest(Path(__file__))).encode()).hexdigest()
    c.OUT = OUT / mode
    c.OUT.mkdir(exist_ok=True, parents=True)
    if mode == "blocked":
        assert np.all(np.diff([int(Path(s).stem) for s in ids]) > 0)
        outer = blocks(len(y), 5)[None, :]
        inner = np.full((1, 5, len(y)), -1, np.int8)
        for f in range(5):
            tr = outer[0] != f
            inner[0, f, tr] = blocks(tr.sum(), 3)
        xs = {"clinical": clinical, "combined": np.column_stack([clinical, data["original"]])}
    elif mode == "colour":
        xs = {key: np.column_stack([clinical, data[key]]) for key in ("grey", "balanced")}
    else:
        xs = {"file": meta, "bytes": meta[:, :1]}
    for r, part in enumerate(outer):
        for f in range(5):
            test = part == f
            val = inner[r, f]
            assert np.array_equal(val == -1, test)
            for subset in [test, ~test] + [val == k for k in range(3)]:
                assert len(np.unique(y[subset])) == 2
            for key, x in xs.items():
                name = f"r{r:02d}-{key}"
                c.evaluate(name, f, x, y, test, val, 20261208 + r*100 + f, ids, sig)
                path = c.OUT / f"{name}-f{f}.npz"
                with np.load(path) as z:
                    if mode == "colour" and r == 0:
                        with np.load(f"runs/controls/{key}-f{f}.npz") as base:
                            np.testing.assert_allclose(z["pred"], base["pred"], atol=1e-10, rtol=0)
                    print(mode, name, f, str(z["metadata"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["blocked", "colour", "metadata"])
    with threadpool_limits(limits=2):
        main(parser.parse_args().mode)
