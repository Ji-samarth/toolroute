"""Invariants of the research fixtures and validation cost."""
import json
import unittest

import numpy as np

from selective import FIXTURES, LABELS, OUT, distinct, examples, operating_point, training


class RoutingChecks(unittest.TestCase):
    def test_splits(self):
        holdout = [line.split("\t") for line in (FIXTURES / "holdout.tsv").read_text().splitlines()]
        for label in LABELS:
            self.assertEqual(sum(k == label for k, _ in holdout), 12)
        rows = [training(), list(examples("calibration")), list(examples("policy")),
                [(q, LABELS.index(k)) for k, q in holdout]]
        self.assertEqual(list(map(len, rows)), [2410, 72, 72, 144])
        distinct(*rows)
        with self.assertRaises(ValueError):
            distinct([("Hello!", 1)], [("hello", 2)])

    def test_wrong_action_cost(self):
        logits = np.zeros((3, 12))
        logits[:, 0] = 10
        _, points = operating_point(logits, [("", 0), ("", 1), ("", 8)], 1,
                                    np.array([True, False, False]), 2)
        self.assertTrue(all(row["loss"] == 5 for row in points))

    def test_evaluation(self):
        stats = json.loads((OUT / "evaluation.json").read_text())
        for method in stats["models"].values():
            table = np.array(method["confusion"])
            self.assertEqual(table.sum(), 144)
            self.assertEqual(table[6, :6].sum(), method["unsupported"])
            self.assertEqual(np.trace(table[:6, :6]), method["correct"])
            self.assertEqual(table[:, :6].sum(), method["predicted"])
