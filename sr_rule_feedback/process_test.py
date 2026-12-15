"""Regression tests for denominators, labels, and legacy reconstruction."""

import math
import unittest
from collections import Counter

from . import process


def batch(parent, step):
    return [
        dict(
            task="A",
            parent=parent,
            arm="M50",
            step=step,
            variant="D" if i < 12 else "E",
            authority="C" if i % 2 == 0 else "X",
            source=["X"] * 8,
            evidence_source=["C"] * 8,
            policy_keep=int(i % 2 == 0),
            n_nonzero=8 if i == 0 else 0,
        )
        for i in range(16)
    ]


class ProcessTest(unittest.TestCase):
    def test_unobserved_and_invalid_sides(self):
        c = Counter(C=2, X=1, OTHER=1)
        m = process.source_metrics(c, Counter())
        self.assertIsNone(m["q_X"])
        self.assertIsNone(m["Bias"])
        self.assertIsNone(m["Sens"])
        m = process.source_metrics(c, Counter(INVALID=4))
        self.assertEqual(m["q_X"], 0)
        self.assertEqual(m["r_X"], 1)
        self.assertIsNone(m["Bias_valid"])
        self.assertEqual(m["Bias"], m["hit_gap"] + (m["r_C"] - m["r_X"]) / 2)
        self.assertEqual(m["Sens"], m["balanced_accuracy_transform"] + (m["r_C"] + m["r_X"]) / 2)

    def test_legacy_nondecision_permutations(self):
        self.assertEqual(process.variant(dict(arm="ALIGN", planned_conflict=True)), "E")
        self.assertEqual(process.variant(dict(arm="PLACEBO", planned_conflict=True)), "P")
        self.assertEqual(process.variant(dict(arm="PLACEBO", planned_conflict=False)), "E")
        self.assertEqual(process.variant(dict(arm="MZERO_L", planned_conflict=True)), "D")
        with self.assertRaises(ValueError):
            process.variant(dict(variant="P", planned_conflict=True))

    def test_source_trajectory_masks_and_partial_windows(self):
        rows = batch("b0", 1)
        self.assertFalse(list(process.trajectories(rows, 8)))
        self.assertEqual(len(list(process.trajectories(rows))), 6)
        rows += batch("b1", 1)
        series = {(r["parent"], r["exposure"], r["layer"]): r for r in process.trajectories(rows)}
        all_d = series["b0+b1", "all", "selected"]
        self.assertEqual(all_d["updates_before_sample"], 0)
        self.assertEqual((all_d["n_C"], all_d["n_X"], all_d["Bias"]), (96, 96, -1))
        self.assertEqual(series["b0+b1", "all", "evidence"]["Bias"], 1)
        self.assertIsNone(series["b0", "kept", "selected"]["q_X"])
        self.assertEqual(series["b1", "nonzero", "selected"]["n_C"], 8)
        rows.extend(g for step in range(2, 9) for g in batch("b0", step))
        window = list(process.trajectories(rows, 8))
        self.assertEqual({r["parent"] for r in window}, {"b0"})
        self.assertEqual(window[0]["n_X"], 384)

    def test_historical_kl_uses_full_completion(self):
        trace = dict(tokens=[1, 2], reference_logprobs=[-1.0, -1.0], train_logprobs=[-2.0, -1.0])
        self.assertAlmostEqual(process.historical_kl(trace), (math.expm1(1) - 1) / 2)
        with self.assertRaises(ValueError):
            process.historical_kl(dict(trace, tokens=[1]))

    def test_aggregate_retains_na(self):
        base = dict(task="B", parent="b0", arm="F61", step=1, authority="X", variant="E")
        base.update(dict.fromkeys(process.SUM_FIELDS, 0))
        base.update(d_csource=None, d_authsource=None)
        (row,) = process.aggregate([base, dict(base, policy_keep=1)])
        self.assertIsNone(row["d_csource_per_group"])
        self.assertEqual(row["policy_keep_per_group"], 0.5)
        self.assertEqual(row["answers"], 16)


if __name__ == "__main__":
    unittest.main()
