"""Aggregate checks for the calibration and training-cost addendum."""
import csv
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "study"))
from neural_cost import parameter_counts, summarise


def read(file):
    with (ROOT / "reports" / "review" / file).open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


class AddendumChecks(unittest.TestCase):
    def test_public_logs(self):
        rows = read("neural-training-cost.csv")
        self.assertEqual([list(row.values()) for row in rows],
                         [list(map(str, row)) for row in summarise()])
        self.assertEqual(sum(int(row["epochs"]) for row in rows), 37986)
        self.assertEqual(sum(int(row["inner_fits"]) + int(row["refits"]) for row in rows), 720)
        self.assertEqual(parameter_counts(), {"restored": 28090146, "grey-fusion": 28090146,
                         "matched-image": 28019042, "matched-clinical": 21954})

    def test_calibration(self):
        tab = {r["model"]: r for r in read("calibration-summary.csv")}
        rows = read("joint-calibration-intervals.csv")
        expected = {(model, metric) for model in ("clinical", "clinical_image", "fusion",
                    "fusion_recal", "ensemble", "ensemble_recal") for metric in ("joint_intercept", "slope")}
        self.assertEqual(len(rows), len(expected))
        self.assertEqual({(r["model"], r["metric"]) for r in rows}, expected)
        for r in rows:
            est = float(r["estimate"])
            self.assertAlmostEqual(est, float(tab[r["model"]][r["metric"]]), places=6)
            self.assertLess(float(r["lower"]), est)
            self.assertGreater(float(r["upper"]), est)
            self.assertEqual([r[k] for k in ("n", "repeats", "draws", "seed")],
                             ["5717", "3", "2000", "20261208"])


if __name__ == "__main__":
    unittest.main()
