"""Public checks need only the published summaries and NumPy."""

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "study"))
import fold_schedule as fs


def rows(name):
    with (root / "reports/review" / name).open() as fp:
        return list(csv.DictReader(fp))


class PublicChecks(unittest.TestCase):
    def test_schedule_structure(self):
        data = fs.read_schedule(fs.SCHEDULE, json.loads(fs.AUDIT.read_text()))
        self.assertEqual(len(data), 120)
        self.assertEqual(sum(map(len, data.values())), 5717 * 10 * 5)

    def test_round_trip_and_corruption(self):
        y = np.tile([1, 0], 30)
        outer = np.array([(np.arange(60) + r) % 5 for r in range(10)], dtype=np.int8)
        inner = np.full((10, 5, 60), -1, dtype=np.int8)
        for r in range(10):
            for f in range(5):
                for label in (0, 1):
                    mask = (outer[r] != f) & (y == label)
                    inner[r, f, mask] = np.arange(mask.sum()) % 3
        audit = dict(
            negative=30,
            positive=30,
            n=60,
            outer_sha256=fs.fingerprint(outer),
            inner_sha256=fs.fingerprint(inner),
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.csv"
            fs.encode(y, outer, inner, p)
            a, b = fs.decode(fs.read_schedule(p, audit), y)
            fs.verify(audit, a, b)
            b[0, 0, 0] = 0
            with self.assertRaises(ValueError):
                fs.verify(audit, a, b)
            p.write_text(p.read_text().replace(",F", ",Q", 1))
            with self.assertRaises(ValueError):
                fs.read_schedule(p, audit)

    def test_paired_means(self):
        values = rows("colour-paired.csv")
        self.assertEqual(len(values), 10)
        intervals = rows("colour-intervals.csv")
        self.assertEqual(len(intervals), 15)
        for r in intervals:
            a, b = r["first"], r["second"]
            if a.startswith("block_"):
                continue
            mean = np.mean([float(v[a]) - (float(v[b]) if b else 0) for v in values])
            self.assertAlmostEqual(mean, float(r["estimate"]), places=12)
            self.assertLess(float(r["lower"]), float(r["upper"]))
        self.assertEqual(len(rows("controls-folds.csv")), 210)

    def test_neural_panels(self):
        panel = {r["model"]: r for r in rows("../article/performance-by-panel.csv")
                 if r["panel_repeats"] == "3"}
        expected = {(str(r), str(f), s) for r in range(1, 4) for f in range(5)
                    for s in ("first", "second", "third")}
        for arm in ("image", "clinical"):
            folds = rows(f"matched-{arm}/folds.csv")
            self.assertEqual(len(folds), len(expected))
            self.assertEqual({(x["repeat"], x["fold"], x["seed"]) for x in folds}, expected)
            values = [x for x in rows(f"matched-{arm}/repeats.csv") if x["model"] == "seed_mean"]
            self.assertEqual(sorted(x["repeat"] for x in values), ["1", "2", "3"])
            for key in ("auroc", "brier"):
                self.assertAlmostEqual(np.mean([float(x[key]) for x in values]),
                                       float(panel[arm + "_net"][key]), places=12)
        contrasts = rows("../article/matched-neural-contrasts.csv")
        self.assertEqual(len(contrasts), 3)
        for c in contrasts:
            self.assertEqual(c["repetitions"], "3")
            delta = float(panel[c["first"]]["auroc"]) - float(panel[c["second"]]["auroc"])
            self.assertAlmostEqual(delta, float(c["auroc_difference"]), places=12)
            self.assertLess(float(c["lower"]), delta)
            self.assertLess(delta, float(c["upper"]))

    def test_recalibration_and_average(self):
        data = rows("calibration-check.csv")
        for r in rows("calibration-summary.csv"):
            subset = [x for x in data if x["model"] == r["model"]]
            self.assertEqual(len(subset), 3)
            for k in ("brier", "slope", "joint_intercept", "nb20", "mean", "auroc"):
                self.assertAlmostEqual(
                    np.mean([float(x[k]) for x in subset]), float(r[k])
                )


if __name__ == "__main__":
    unittest.main()
