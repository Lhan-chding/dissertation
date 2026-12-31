"""Verify treatment balance, held-out pairing and policy lineage."""

from collections import Counter
from pathlib import Path
from unittest import TestCase, skipUnless
from unittest.mock import patch

from . import dev96
from . import m50_fork as fork
from . import m50_panel as panel


class ForkTests(TestCase):
    def test_exposure(self):
        total = Counter()
        for s in range(4):
            n = Counter()
            for j in range(6):
                st, o, groups = panel.plan(s, j)
                self.assertEqual(groups["R"]["BI"] + groups["T"]["BI"], 1)
                self.assertEqual(groups["R"]["ONE"], 1)
                self.assertEqual(groups["T"]["ONE"], 0)
                if "C" in groups:
                    self.assertEqual(groups["C"]["ONE"], groups["C"]["BI"])
                for role, m in groups.items():
                    for a, k in m.items():
                        n[a, role] += k
                        total[a, role, o] += k
                        total[a, role, st] += k
            self.assertEqual([n[a, r] for a in ("ONE", "BI") for r in "CRT"], [3, 6, 0, 3, 3, 3])
        for a, counts in (("ONE", (12, 24, 0)), ("BI", (12, 12, 12))):
            for role, count in zip("CRT", counts, strict=True):
                for order in ("RT", "TR"):
                    self.assertEqual(total[a, role, order], count // 2)
                for st in range(4):
                    self.assertEqual(total[a, role, st], count // 4)

    def test_m50_control(self):
        r = {"policies": {"START": dev96.M50, "M50": dev96.M50}}
        self.assertEqual(fork.endpoint(r, "M50")["policies"], {"M50": dev96.M50})
        self.assertNotEqual(fork.branch(r, "ONE")["run_id"], fork.branch(r, "BI")["run_id"])

    def test_shared_rejects_score_drift(self):
        score = dict(full_text="ok", J_train=1, target=1, prompt_tensor_hash="same", adv_raw=1)

        def fake(ident, rows, arm):
            return [(None, [dict(score, target=int(arm == "BI"))], {"sha256": "same"})]

        with (
            patch.object(fork, "shared", side_effect=fake),
            self.assertRaisesRegex(ValueError, "Different shared samples"),
        ):
            fork.registration({}, [], True)

    @skipUnless(Path("m50fork/dev.jsonl").exists(), "requires new material")
    def test_inputs(self):
        rows, dev = [panel.read_rows(panel.OUT / f"{k}.jsonl") for k in ("train", "dev")]
        panel.validate(rows, dev)
        changed = [dict(rows[0], policy_keep={"ONE": 0, "BI": 0}), *rows[1:]]
        if changed == rows:
            changed[0]["policy_keep"] = {"ONE": 1, "BI": 1}
        with self.assertRaisesRegex(ValueError, "Wrong treatment"):
            panel.validate(changed, dev)
        with self.assertRaisesRegex(ValueError, "Imperfect swap"):
            panel.validate(rows, [dict(dev[0], seeds=["0"]), *dev[1:]])
        self.assertFalse({x["image_sha256"] for x in rows} & {x["image_sha256"] for x in dev})
