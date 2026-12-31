"""Validate the frozen secondary START panel independently of M50."""

import unittest
from pathlib import Path

from .dev96_start import panel, summarize


class BaselineTests(unittest.TestCase):
    @unittest.skipUnless(Path("kit/data/dev.jsonl").is_file(), "needs original kit")
    def test_schedule(self):
        jobs, first = panel(Path("kit").resolve())
        self.assertEqual((len(jobs), len(first)), (73, 3))
        self.assertEqual([s["step"] for s in first], [1] * 3)
        self.assertEqual([x["step"] for x in jobs[64:]], [2] * 3 + [3] * 3 + [4] * 3)
        self.assertEqual(len({s["key"] for s in jobs + first}), 76)
        for a, b in zip(jobs[:32], jobs[32:64], strict=True):
            self.assertEqual((a["condition"], b["condition"]), ("DEV_D2", "DEV_D3"))
            self.assertEqual(a["group_seed"], b["group_seed"])
            self.assertEqual(a["authority"], "C")
            self.assertEqual(b["authority"], "C")

    def test_group_sign(self):
        scores = [
            dict(
                draw=i,
                target=int(i < 2),
                J_train=int(i == 0),
                source="C" if i < 2 else "R",
                evidence_C_complete=int(i < 3),
            )
            for i in range(8)
        ]
        r = summarize(scores)
        self.assertEqual((r["hits"], r["J"], r["F"], r["evidence"], r["mixed"]), (2, 1, 6, 3, 1))
        with self.assertRaises(ValueError):
            summarize(scores[:-1] + scores[:1])
