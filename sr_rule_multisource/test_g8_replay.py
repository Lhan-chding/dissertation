"""Use synthetic rows to exercise the matched D3-T replay checks."""

import unittest
from pathlib import Path

from . import g8_replay as replay


class TReplay(unittest.TestCase):
    @unittest.skipUnless(Path("kit/data/train.jsonl").is_file(), "requires the original v2 panel")
    def test_plan(self):
        rows = replay.panel(Path("kit"))
        self.assertEqual(len(rows), 12)
        self.assertEqual([r["slot"] for r in rows[:3]], [3, 11, 15])
        self.assertEqual(len({r["group_seed"] for r in rows}), 12)
        self.assertEqual(sum(r["policy_keep"]["BI"] for r in rows), 6)

    def test_audit(self):
        hit = dict(
            target=1,
            J_train=0,
            J_eval=0,
            evidence=[dict(series="ReportT")] * 2,
            diagnostic="unknown certificate cell",
        )
        rows = [
            hit,
            dict(hit, J_eval=1, diagnostic="eval_only", evidence=None),
            dict(hit, target=0),
            dict(hit, J_train=1, J_eval=1),
        ]
        train = replay.audit(rows, "J_train")
        self.assertEqual(
            (train["lost"], train["ReportT_only"], train["series"]["ReportT"]), (2, 1, 2)
        )
        self.assertEqual(replay.audit(rows, "J_eval")["lost"], 1)
        self.assertEqual(hit["J_train"], 0)

    @staticmethod
    def batch(step):
        row = dict(
            step=step,
            slot=12,
            root_id="x",
            key="x.T",
            group_seed="9223372036854775806",
            order="TR",
            policy_keep={"ONE": 0, "BI": 1},
        )
        start = [
            dict(
                row,
                arm="START",
                seed=row["group_seed"],
                draw=i,
                source="T" if i < 2 else "R",
                target=int(i < 2),
                J_train=int(i < 2),
                J_eval=int(i < 2),
                prompt_tensor_hash="input",
                trajectory_sha256="raw",
                full_text=str(i),
            )
            for i in range(8)
        ]
        train = [dict(s, arm=a) for a in ("ONE", "BI") for s in start]
        return row, start, train

    def test_require_first_batch_reuse(self):
        row, start, train = self.batch(1)
        self.assertTrue(replay.paired(row, start, train)["reused"])
        with self.assertRaisesRegex(ValueError, "Changed first"):
            replay.paired(row, start, [dict(train[0], full_text="different"), *train[1:]])

    def test_paired(self):
        row, start, train = self.batch(2)
        train[0].update(target=0, J_train=0, J_eval=0, source="R")
        train[-1].update(target=1, J_train=1, J_eval=1, source="T")
        result = replay.paired(row, start, train[::-1])
        self.assertEqual([result[k]["hits"] for k in ("START", "ONE", "BI")], [2, 1, 3])
        self.assertEqual((result["ONE"]["loss"], result["BI"]["gain"]), (1, 1))
        for mod in (dict(seed="2"), dict(draw=4), dict(prompt_tensor_hash="other")):
            with self.assertRaises(ValueError):
                replay.paired(row, start, [dict(train[0], **mod), *train[1:]])
