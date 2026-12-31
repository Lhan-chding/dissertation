"""Regression checks for the offline four-update audit."""

import importlib.util
import math
import unittest

from . import dev96_train as audit


class TrainReplay(unittest.TestCase):
    def test_kl_direction_and_alignment(self):
        self.assertEqual(audit.kl_mean([-1.0, -1.0], [-1.0, -1.0]), 0.0)
        self.assertAlmostEqual(audit.kl_mean([-2.0, -1.0], [-1.0, -1.0]), (math.e - 2) / 2)
        for invalid in ([], [-1.0, -1.0], [float("nan")]):
            with self.assertRaises(ValueError):
                audit.kl_mean([-1.0], invalid)

    def test_wrong_draw_trace_or_masked_advantage(self):
        score = dict(
            request_id="x", root_id="r", policy_keep=0, kl_keep=1, adv_used=0.0, adv_raw=1.0
        )
        raw = dict(tokens=[3], sampler_logprobs=[-1.0])
        trace = dict(
            raw,
            row_id="x",
            qid="r",
            policy_keep=0,
            kl_keep=1,
            advantage=0.0,
            train_logprobs=[-1.0],
            reference_logprobs=[-1.0],
        )
        self.assertEqual(audit.verify_draw(score, score, raw, trace), 0.0)
        for change in (
            dict(row_id="other"),
            dict(tokens=[4]),
            dict(advantage=1),
            dict(policy_keep=1),
        ):
            with self.assertRaisesRegex(ValueError, "trace mismatch"):
                audit.verify_draw(score, score, raw, dict(trace, **change))
        with self.assertRaisesRegex(ValueError, "Changed advantage"):
            audit.verify_draw(dict(score, adv_used=1), score, raw, trace)

    def test_evidence_failure_vs_answer_vs_eval_only(self):
        p = dict(V=1, certificate_grammar=0, certificate_reason="unknown certificate cell")
        hit = dict(json_valid=1, target=1, A=1, J_eval=0, J_train=0, projections={"T": p})
        self.assertEqual(audit.reason(hit), "unknown certificate cell")
        self.assertEqual(audit.reason(dict(hit, A=0)), "answer")
        self.assertEqual(audit.reason(dict(hit, J_eval=1)), "eval_only")
        self.assertEqual(audit.reason(dict(hit, target=0)), "binding_miss")
        self.assertEqual(audit.reason(dict(hit, json_valid=0)), "invalid_json")
        self.assertEqual(audit.reason(dict(hit, projections={"T": {"V": 0}})), "protocol")

    @unittest.skipUnless(importlib.util.find_spec("edges"), "requires frozen v2 kit")
    def test_group_F_and_observed_direction_are_different(self):
        row = dict(
            step=1,
            slot=0,
            key="k",
            root_id="x",
            authority="T",
            order="TR",
            policy_keep={"ONE": 0, "BI": 1},
            kl_keep=1,
            variant="D3",
            private={"vectors": {"C": [3, 4], "R": [4, 5], "T": [1, 2]}},
        )
        good = dict(source="T", matches=["T"], target=1, J_train=1, J_eval=1, json_valid=1, F=16)
        other = dict(good, source="R", matches=["R"], target=0, J_train=0, J_eval=0)
        scores = [good] * 4 + [other] * 4
        groups = [audit.group(row, scores, a) for a in ("ONE", "BI")]
        counts = audit.coverage(groups)
        self.assertFalse(groups[0]["active"])
        self.assertEqual(counts["BI"]["T->R/positive_vs_rival"], 1)
        self.assertEqual(counts["BI"]["T->C/F_positive"], 1)
        self.assertEqual(counts["BI"]["T->C/positive_vs_rival"], 0)
        self.assertEqual(counts["ONE"]["T->R/positive_vs_rival"], 0)
        with self.assertRaisesRegex(ValueError, "Changed F"):
            audit.group(row, [dict(good, F=0), *scores[1:]], "BI")

    @unittest.skipUnless(importlib.util.find_spec("edges"), "requires frozen v2 kit")
    def test_shared_report_has_no_direct_contrast(self):
        row = dict(
            step=1,
            slot=1,
            key="k",
            root_id="x",
            authority="R",
            order="RT",
            policy_keep={"BI": 1},
            kl_keep=1,
            variant="H",
            private={"vectors": {"C": [3, 4], "R": [4, 5], "T": [4, 5]}},
        )
        good = dict(
            source="SHARED", matches=["R", "T"], target=1, J_train=1, J_eval=1, json_valid=1, F=7
        )
        other = dict(good, source="C", matches=["C"], target=0, J_train=0, J_eval=0)
        g = audit.group(row, [good] + [other] * 7, "BI")
        self.assertEqual(g["edges"]["T"]["active_status"], "NA")
        self.assertEqual(g["edges"]["C"]["active_positive"], 1)
