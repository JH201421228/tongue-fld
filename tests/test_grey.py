"""Checks with synthetic inputs and published summaries only."""
import csv
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "study"))
from grey_inputs import GreyImages, convert


class GreyChecks(unittest.TestCase):
    def test_conversion(self):
        pixels = np.array([[[[0,0,0],[255,255,255],[255,0,0],[0,255,0],[0,0,255]]]],np.uint8)
        expected = np.array([[[0,255,76,150,29]]],np.uint8)
        np.testing.assert_array_equal(convert(pixels),expected)
        np.testing.assert_array_equal(GreyImages(expected)[0],np.repeat(expected[0,:,:,None],3,axis=2))

    def test_against_opencv(self):
        try:
            import cv2
        except ImportError:
            self.skipTest("OpenCV not installed")
        generator = np.random.default_rng(123)
        for _ in range(10):
            rgb = generator.integers(0,256,(480,480,3),dtype=np.uint8)
            np.testing.assert_array_equal(convert(rgb),cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY))

    def test_recalibration(self):
        with (ROOT / "reports/review/table8-ranks.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows),30)
        self.assertEqual(len({(r["model"],r["repeat"],r["fold"]) for r in rows}),30)
        for row in rows:
            self.assertGreater(float(row["slope"]),0)
            self.assertEqual(int(row["changed_within_fold_ranks"]),0)
            self.assertAlmostEqual(float(row["auroc_before"]),float(row["auroc_after"]),places=12)
