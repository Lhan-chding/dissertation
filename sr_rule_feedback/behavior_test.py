"""Regression tests for strict denominators, pairing, shared schedules and interventions."""

import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import behavior as b


class BehaviorTests(unittest.TestCase):
    def test_q_ind_pair_sba_invalid(self):
        rows = {}
        for side in "CX":
            for d in range(4):
                ok = d < 2 if side == "C" else d >= 2
                rows[side, d] = dict(
                    target=int(ok),
                    c_known=ok,
                    source=side if ok else "INVALID",
                    S=int(ok),
                    B=int(ok and d != 3),
                    A=1,
                    evidence_source="X",
                )
        m = b.canonical_metrics("A", rows, 4)
        self.assertEqual((m["Q_ind"], m["Q_pair"], m["Q_SBA"]), (0.25, 0, 0.125))
        self.assertEqual((m["only_C"], m["only_X"], m["neither"]), (0.5, 0.5, 0))
        self.assertEqual((m["r_X"], m["unknown_C"], m["Sens"], m["Bias"]), (0.5, 0.5, 0.5, 0))
        self.assertEqual(m["evidence_Bias"], -1)
        del rows["X", 3]
        with self.assertRaises(KeyError):
            b.canonical_metrics("A", rows, 4)

    def test_stable_invalid_is_not_alias_consistency(self):
        def grid(source):
            return {
                (f"{n}_{code}", 0): dict(
                    north=n,
                    code=code,
                    authority=a,
                    source=source or a,
                    observed=None if source else a,
                    target=int(not source),
                )
                for n in "CX"
                for code, a in [("North", n), ("South", "X" if n == "C" else "C")]
            }

        for forced in ("INVALID", None):
            result = b.alias_metrics(grid(forced), False)
            for k in (
                "all_four",
                "request_consistent",
                "mapping_consistent",
                "double_consistent",
                "double_correct",
            ):
                self.assertEqual(result[k], int(not forced))

    def test_paired_strata_bootstrap(self):
        for n in (16, 32, 64, 96, 256):
            weights = b.bootstrap(n)
            self.assertTrue((weights.reshape(b.N_BOOT, 4, n // 4).sum(axis=2) == n // 4).all())
        by_stratum = np.repeat([0, 1, 1, 0], 8)
        result = b.summarize({"q": by_stratum})["q"]
        self.assertEqual(set(result.values()), {0.5})
        with self.assertRaises(ValueError):
            b.vectors({("a", str(i)): {"metric": 0} for i in range(8)})

    def test_parent_average_before_resampling(self):
        specs = [
            dict(task="A", name="interaction", weights=dict(M50=1, MZERO_L=-1, P_ON=-1, P_OFF=1))
        ]
        main = {}
        for parent, sign in [("b0", 1), ("b1", -1)]:
            for arm in specs[0]["weights"]:
                q = 0.5 + sign * np.arange(256) / 1024 if arm == "M50" else np.full(256, 0.5)
                main["A", parent, arm] = dict.fromkeys(b.MAIN_METRICS, q)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertEqual(b._effects(out, main, specs, {}, {}, False), 3)
            with (out / "main2_contrasts.csv").open() as f:
                avg = list(csv.DictReader(f))[-1]
            self.assertEqual(avg["parent"], "avg")
            self.assertTrue(
                all(
                    float(avg[k]) == 0
                    for k in ("point_pp", "lo95_pp", "hi95_pp", "lo99_pp", "hi99_pp")
                )
            )
            del main["A", "b1", "P_OFF"]
            self.assertEqual(b._effects(out, main, specs, {}, {}, False), 0)

    def test_dev_prefix_auc_and_gap(self):
        dev = {}
        for step in range(0, 25, 2):
            arm = "START" if step == 0 else "M50" if step <= 8 else "EARLY"
            dev["B", "b0", arm, step] = dict(arm=arm, q_X=step / 24, x_X=1 - step / 24, step=step)
        curves, intervals = b.dev_series(dev)
        early = [r for r in curves if r["arm"] == "EARLY"]
        self.assertEqual(len(early), 13)
        self.assertEqual(early[4]["source_arm"], "M50")
        self.assertAlmostEqual(intervals[0]["auc_mean"], 0.5)
        self.assertEqual([r["first_peak_step"] for r in intervals], [24, 0])
        del dev["B", "b0", "M50", 4]
        self.assertEqual(b.dev_series(dev)[1], [])

    def test_missing_shard_blocks_endpoint(self):
        row = dict(task="B", parent="b1", arm="M50", step="24", panel="MAIN2")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            with (
                patch.object(b, "RUN", base),
                patch.object(b, "folder", lambda r, i: base / str(i)),
            ):
                table, status = b.collect(row, {}, {}, "design")
                self.assertIsNone(table)
                self.assertEqual(len(status["missing"]), 4)
                self.assertNotIn("n", status)


if __name__ == "__main__":
    unittest.main()
