"""Synthetic CPU integration checks against the fixed four-step B3 plan."""

import json
import tempfile
import unittest
from pathlib import Path

from .step4_report import ARMS, _checked, _train, report
from .test_report import KIT, _draw


def _panel(name):
    return map(json.loads, (KIT / "data" / f"{name}.jsonl").read_text().splitlines())


def _inputs(out):
    with (out / "train_scores.jsonl").open("w") as stream:
        for item in _panel("train"):
            if item["step"] > 4:
                continue
            for arm in ARMS:
                for draw in range(8):
                    row = _draw(item, arm, draw)
                    row.update(mode="on_policy", step=item["step"], slot=item["slot"])
                    print(json.dumps(row), file=stream)
    with (out / "dev4.jsonl").open("w") as stream:
        roots = {}
        for item in _panel("dev"):
            root = roots.setdefault(item["root_id"], len(roots))
            for arm in ARMS:
                # The C misses are on different roots despite identical marginals.
                row = _draw(item, "START", 0)
                row.update(arm=arm, seed=item["seeds"][0])
                if item["authority"] == "C" and root == ARMS.index(arm):
                    row.update(
                        source="R",
                        matches=["R"],
                        target=0,
                        B=0,
                        c_strict=0,
                        J_train=0,
                        J_eval=0,
                        A=0,
                        exact_final=0,
                        binding_sum_hit=0,
                    )
                if item["authority"] == "R" and root == 2 and arm == "BI":
                    row.update(J_train=0, J_eval=0)
                if item["authority"] == "T" and root in range(3, 7):
                    row.update(
                        source="INVALID",
                        matches=[],
                        target=0,
                        B=0,
                        c_strict=0,
                        J_train=0,
                        J_eval=0,
                        A=0,
                        exact_final=0,
                        binding_sum_hit=0,
                        json_valid=0,
                        truncated=True,
                        finish_reason="length",
                    )
                print(json.dumps(row), file=stream)


@unittest.skipUnless(KIT and (KIT / "data/dev.jsonl").exists(), "requires frozen B3 kit")
class Step4ReportTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        _inputs(self.out)

    def test_official_and_paired_metrics(self):
        summary = report(KIT, self.out)
        self.assertEqual(summary, json.loads((self.out / "step4_summary.json").read_text()))
        dev = summary["dev"]
        self.assertEqual(dev["review_required"], ["ONE/T", "BI/T"])
        self.assertEqual(dev["roles"]["ONE"]["C"]["sources"]["R"], 1)
        self.assertEqual(dev["roles"]["BI"]["T"]["counts"]["truncated"], 4)
        self.assertEqual(
            dev["paired"]["Q3"], dict(ONE=27, BI=27, both=26, gain=1, loss=1, delta_pp=0)
        )
        self.assertEqual(dev["paired"]["RT"]["ONE"], 28)
        self.assertEqual(dev["paired"]["CR"]["BI"], 31)
        self.assertEqual(dev["paired"]["J"]["BI"], 26)
        self.assertEqual(dev["paired"]["SBA"]["BI"], 27)
        self.assertIn("核查", (self.out / "STEP4_zh.md").read_text())
        self.assertEqual(json.loads((self.out / "dev4_pairs.json").read_text())["roots"], 32)
        for arm in ARMS:
            train = summary["train"][arm]
            self.assertEqual(train["h_replay"], dict(R=96, T=96))
            self.assertEqual(train["windows"]["all"]["total"]["active_positive"], 36)
            self.assertEqual(train["open_separable"]["T->R"], 0 if arm == "ONE" else 6)
            for step in range(1, 5):
                window = train["windows"][f"step{step:02d}"]
                self.assertEqual(window["total"]["mixed"], 16)
                self.assertEqual(window["total"]["active"], 9)
                for role in "CRT":
                    self.assertEqual(window["D3"][role]["hits"], 12)
                    self.assertEqual(window["D3"][role]["J"], 12)

    def test_reject_shadow_mode_and_wrong_slot(self):
        f = self.out / "train_scores.jsonl"
        row = next(_checked(KIT, self.out, train=True))
        for patch in (dict(mode="counterfactual_mask"), dict(slot=17)):
            f.write_text(json.dumps(dict(row, **patch)))
            with self.assertRaises(ValueError):
                next(_checked(KIT, self.out, train=True))

    def test_reject_replay_and_f_mismatch(self):
        rows = list(_checked(KIT, self.out, train=True))
        r = next(r for r in rows if "h_replay" in r)
        r["h_replay"]["d3"]["J_train"] = 1 - r["J_train"]
        with self.assertRaisesRegex(ValueError, "H replay"):
            _train(rows, {}, {})
        r["h_replay"]["d3"]["J_train"] = r["J_train"]
        r["F"] += 1
        with self.assertRaisesRegex(ValueError, "Invalid F"):
            _train(rows, {}, {})
