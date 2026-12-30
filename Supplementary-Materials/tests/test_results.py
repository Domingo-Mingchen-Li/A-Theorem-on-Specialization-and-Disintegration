"""Regression checks for the archived calculations. Standard library only."""
import ast
import csv
import math
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results"


def rows(path):
    with (ROOT / path).open(newline="") as f:
        return list(csv.DictReader(f))


class Results(unittest.TestCase):
    def test_interval_order(self):
        lines = (ROOT / "locations/verify.txt").read_text().splitlines()[1:]
        self.assertEqual(len(lines), 2)
        table = rows("locations/trios.csv")
        for line, order in zip(lines, ["LMH", "LHM"]):
            size, ranges = line.split(" ", 1)
            bounds = dict(zip("LMH", ast.literal_eval(ranges), strict=True))
            for i, j in zip(order, order[1:]):
                self.assertLess(bounds[i][1], bounds[j][0])
            subset = [r for r in table if r["r"] == size[2:]]
            self.assertEqual(len(subset), 3)
            for row in subset:
                lo, hi = bounds[row["location"]]
                value = 1e6 * math.log1p(float(row["CE_percent"]) / 100)
                self.assertTrue(lo < value < hi)

    def test_shape_margins(self):
        lines = (ROOT / "benchmark/certificate.txt").read_text().splitlines()
        for cost in ("1.05", "1.40"):
            for sign in ("up", "concave", "down"):
                line, = [s for s in lines if s.startswith(cost+" "+sign+" ")]
                self.assertGreater(float(line.split()[-1]), 0)

    def test_horizons(self):
        series = []
        for n in (96, 192):
            data = rows(f"allocation/delay{n}.csv")
            self.assertEqual(len(data), 85)
            self.assertTrue(all(r["ok"] == "1" and float(r["grad"]) < 1e-8 for r in data))
            loss = [float(r["loss0"]) for r in data]
            self.assertGreater(max(loss), max(loss[0], loss[-1]))
            series.append(loss)
        self.assertLess(max(abs(x-y) for x,y in zip(*series)), 1e-7)
