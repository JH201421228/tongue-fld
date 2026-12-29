"""Aggregate checks, runnable without any individual participant records."""
import csv
import json
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"reports"/"review"


def read(name):
    with (ROOT/name).open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


class Review(unittest.TestCase):
    def test_published_sex_counts(self):
        mapping=json.loads((ROOT/"sex-mapping.json").read_text())["mapping"]
        groups={r["group"]:r for r in read("subgroup-auroc.csv")}
        for code,sex,neg,pos in [("_1","Male",1219,918),("_2","Female",2471,1109)]:
            self.assertEqual(mapping[code],dict(label=sex,negative=neg,positive=pos,total=neg+pos))
            self.assertEqual(int(groups[sex]["n"]),neg+pos)
            self.assertEqual(int(groups[sex]["positive"]),pos)

    def test_subgroups(self):
        rows=read("subgroup-auroc.csv")
        for group in (rows[:3],rows[3:5],rows[5:]):
            self.assertEqual(sum(int(x["n"]) for x in group),5717)
            self.assertEqual(sum(int(x["positive"]) for x in group),2027)
        for x in rows:
            self.assertAlmostEqual(float(x["combined"])-float(x["clinical"]),float(x["gain"]))

    def test_recalibration(self):
        fits=read("recalibration-fit.csv")
        self.assertEqual(len({(x["model"],x["tag"]) for x in fits}),45)
        self.assertTrue(all(int(x["n_fit"]) in (4573,4574) for x in fits))
        scores=read("recalibration.csv")
        self.assertEqual(len(scores),18)
        for name,auc,brier in [("fusion",.9258,.1102),("ensemble",.9259,.1051)]:
            sub=[x for x in scores if x["model"]==name]
            for k,expected in [("auroc",auc),("brier",brier)]:
                self.assertEqual(round(float(np.mean([float(x[k]) for x in sub])),4),expected)
        self.assertEqual(len(read("recalibration-benefit.csv")),18*36)

    def test_controls(self):
        rows=read("controls-repeats.csv")
        self.assertEqual(len(rows),len({(r["mode"],r["repeat"],r["model"]) for r in rows}))
        self.assertTrue(all(int(r["n"])==5717 and int(r["positives"])==2027 for r in rows))
        for key,auc in [("grey",.8543),("balanced",.8577)]:
            row=next(x for x in rows if x["repeat"]=="1" and x["model"]==key)
            self.assertEqual(round(float(row["auroc"]),4),auc)
        self.assertEqual(sum(int(r["positive"]) for r in read("order-bins.csv")),2027)


if __name__ == "__main__":
    unittest.main()
