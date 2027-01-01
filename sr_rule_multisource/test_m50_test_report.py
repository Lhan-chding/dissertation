import json
from unittest import TestCase

from . import m50_test_report as report


class FrozenTestReportTests(TestCase):
    def setUp(self):
        self.rows = [
            dict(
                key=f"{i}-{o}-{a}",
                root_id=str(i),
                variant="D3",
                order=o,
                authority=a,
                seeds=[str(i * 3 + j)],
            )
            for i in range(256)
            for o in ("RT", "TR")
            for j, a in enumerate("CRT")
        ]
        self.scores = {
            tag: [
                dict(
                    **r,
                    arm=tag.split("-")[-1],
                    seed=r["seeds"][0],
                    draw=0,
                    source=r["authority"],
                    json_valid=1,
                    truncated=0,
                    target=1,
                    J_eval=1,
                    J_train=1,
                    A=1,
                    S=1,
                    B=1,
                    prompt_tensor_hash=r["key"],
                    reference_sha256="ref",
                    policy_sha256=tag,
                )
                for r in self.rows
            ]
            for tag in report.LABELS
        }
        self.dev = {
            i: report.full.matched(
                {
                    a: self.scores["M50" if a == "M50" else f"r{i}-{a}"][:192]
                    for a in ("M50", "ONE", "BI")
                },
                self.rows[:192],
            )
            for i in report.REPS
        }

    def summarize(self):
        return report.summarize(self.scores, self.rows, self.dev)

    def test_pairing_and_independent_reward(self):
        # Two off-target rewards in different roots, one invalid response in a third.
        self.scores["r1-ONE"][5].update(source="R", target=0)
        self.scores["r1-ONE"][11].update(source="R", target=0)
        self.scores["r1-BI"][-1].update(
            source="INVALID", target=0, json_valid=0, J_eval=0, J_train=0, truncated=1
        )
        result = json.loads(json.dumps(self.summarize()))
        r1 = result["test"]["1"]
        self.assertEqual(r1["off_target_eval"]["ONE"], 2)
        self.assertEqual(r1["counts"]["ONE"]["TR"]["joint"]["T"], 254)
        self.assertEqual(r1["counts"]["ONE"]["both"]["J_eval"], 256)
        self.assertEqual(r1["counts"]["BI"]["both"]["J_eval"], 255)
        self.assertEqual(r1["primary"]["gain"], 2)
        self.assertEqual(r1["primary"]["loss"], 1)
        self.assertEqual(result["summary"]["deltas_pp"], [100 / 256, 0, 0])
        self.assertEqual(result["dev_summary"]["deltas_pp"], [0, 0, 0])
        text = report.render(result)
        self.assertIn("|r1|256|254|255|2|1|", text)
        self.assertIn("|r1|32|32|32|0|0|", text)
        self.assertIn("|r1-BI|1535|1|0|", text)

    def test_changed_input_or_policy(self):
        for key, value in (
            ("prompt_tensor_hash", "x"),
            ("policy_sha256", "x"),
            ("reference_sha256", "x"),
            ("seed", "9999"),
            ("draw", 1),
            ("variant", "D2"),
            ("arm", "BI"),
            ("key", "x"),
        ):
            with self.subTest(key=key):
                s = self.scores["r1-ONE"][0]
                old = s[key]
                s[key] = value
                with self.assertRaises(ValueError):
                    self.summarize()
                s[key] = old

    def test_incomplete(self):
        self.scores["M50"].pop()
        with self.assertRaisesRegex(ValueError, "Incomplete draws"):
            self.summarize()
        self.scores.pop("r2-BI")
        with self.assertRaisesRegex(ValueError, "Missing model"):
            self.summarize()
