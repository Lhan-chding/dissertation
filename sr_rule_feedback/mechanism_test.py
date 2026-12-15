"""CPU regressions for paired source probes and independent M50 interventions."""
from __future__ import annotations

import copy
import json
import math
import unittest
from unittest.mock import MagicMock

from . import mechanism as m
from . import mechanism_summary as summary


class MechanismTest(unittest.TestCase):
    def task(self, k=3):
        return dict(query=dict(k=k, selected_categories=["zz", "aa", "cc"][:k]),
                    world=dict(categories=["aa", "cc", "zz"], series=dict(Beta=[12, 24, 32])),
                    report_beta=dict(aa=15, cc=28, zz=38))

    def test_all_binding_vectors_in_query_order_and_reverse(self):
        for k in (2, 3):
            task = self.task(k)
            family = m.binding_candidates(task)["families"]["bindings"]
            self.assertEqual(len(family["candidates"]), 2 ** (k + 1))
            names = task["query"]["selected_categories"]
            for candidate in family["candidates"]:
                text = family["context"] + candidate["text"] + '"answer":0}'
                parsed = json.loads(text)
                self.assertEqual(parsed["selected"], names)
                self.assertEqual([e["category"] for e in parsed["evidence"]], names * 2)
                canonical = parsed["bindings"][::1 if candidate["order"] == "forward" else -1]
                self.assertEqual([b["category"] for b in canonical], names)
                self.assertEqual("".join("X" if b["operand"] == task["report_beta"][b["category"]]
                                         else "C" for b in canonical), candidate["vector"])
        task["report_beta"]["aa"] = 12
        with self.assertRaises(ValueError):
            m.binding_candidates(task)

    def test_vector_logsumexp_and_length(self):
        plan = m.binding_candidates(self.task(2))
        scores = [dict(logprob=-1000. if c["vector"] == "CC" else -1002., token_count=2)
                  for c in plan["families"]["bindings"]["candidates"]]
        result = m.binding_metrics(plan, scores)
        self.assertAlmostEqual(result["bindings"]["margin"], 2.)
        self.assertAlmostEqual(result["bindings"]["q_mixed"], 2 / (math.exp(2) + 3))
        self.assertAlmostEqual(result["per_token"]["margin"], 1.)
        with self.assertRaises(ValueError):
            m.binding_metrics(plan, scores[:-1])

    def test_common_prefix_check(self):
        backend = MagicMock()
        plan = m.binding_candidates(self.task(2))
        public = {"prompt": "test"}
        family = plan["families"]["bindings"]
        backend.candidates.return_value = [dict(context_token_ids=[1, 2], merged_decoded=family["context"] + c["text"],
                                                token_count=1, tokens=[4], token_logprobs=[-2.], logprob=-2.)
                                           for c in family["candidates"]]
        prefix = backend.prepare.return_value["inputs"]["input_ids"][0].tolist
        prefix.return_value = [1, 2]
        record = dict(plan=plan, public=public)
        self.assertEqual(m._score_view(backend, record, "e1_B")["metrics"]["source_M"], 0.)
        prefix.return_value = [1]
        with self.assertRaises(ValueError):
            m._score_view(backend, record, "e1_B")

    @unittest.skipUnless((m.PLAN / "tools/feedback.py").exists(), "Requires SRRF_PLAN")
    def test_all_forks_and_px_balance(self):
        feedback = m._reference()
        row = dict(task="B", parent="b0", pre="6", batch="7")
        rewards = [0] * 5 + [1] * 3
        raw = list(feedback.group_advantages(rewards))
        groups = [dict(slot=i, group_id=i, arm="M50", parent="b0", task="B_VALUES", step=7, J=rewards,
                       c_strict=rewards, authority="chart" if i < 8 else "report", planned_conflict=i % 8 < 6,
                       advantage_nominal=raw, advantage_effective=raw) for i in range(16)]
        sources = ["C", "X"] * 64
        perms = {m.group_key(row, slot): [feedback.e1_permutation(m.group_key(row, slot), k) for k in range(8)]
                 for slot in range(8, 14)}
        frozen = copy.deepcopy(groups)
        results = {}
        for b in m.BRANCHES:
            result, audits = m.transform(dict(row, branch=b), groups, sources, feedback, perms)
            self.assertEqual(len(result), 128)
            self.assertTrue(all(g["kl_keep"] == 1 for g in audits))
            results[b] = result
        self.assertEqual(groups, frozen)
        self.assertEqual(results["TRUE"], raw * 16)
        self.assertEqual(results["ALL_ZERO"], [0.] * 128)
        self.assertEqual(results["C_OFF"], [0.] * 48 + raw * 10)
        self.assertEqual(results["X_OFF"], raw * 8 + [0.] * 48 + raw * 2)
        self.assertEqual(results["BOTH_OFF"], ([0.] * 48 + raw * 2) * 2)
        for i in range(128):
            expected = raw if 64 <= i < 112 else [raw[i % 8]] * 8
            self.assertEqual(sorted(results[f"PX{k}"][i] for k in range(8)), sorted(expected))
        with self.assertRaises(ValueError):
            m.transform(dict(row, branch="PRE"), groups, sources, feedback, perms)
        with self.assertRaises(ValueError):
            m.transform(dict(row, branch="TRUE"), groups[::-1], sources, feedback, perms)

    def test_matching_roots_and_eight_permutations(self):
        def panel(value):
            return summary._paired({(str(i // 4), i): {("M", "C"): value, ("M", "X"): -value}
                                    for i in range(16)}, 16)

        states = {"TRUE": panel(10), "PRE": panel(0), **{f"PX{i}": panel(i) for i in range(7)}}
        self.assertNotIn("TRUE-mean_PX", dict(summary._effects(states)))
        states["PX7"] = panel(7)
        effect = dict(summary._effects(states))["TRUE-mean_PX"]
        result = {r["view"]: r for r in summary._estimate(effect, {})}
        self.assertEqual(result["G"]["estimate"], 13.)
        self.assertEqual(result["G"]["ci99_low"], 13.)
        self.assertEqual(result["U"]["estimate"], 0.)
        self.assertEqual(result["X"]["estimate"], -6.5)
        with self.assertRaises(ValueError):
            summary._combine([effect, {}], [1., -1.])

    def test_equal_parent_resampling_keeps_shared_items_together(self):
        panels = {}
        for p, sign in (("b0", -1), ("b1", 1)):
            vals = {(str(i // 4), i): {("M", "C"): sign * i} for i in range(16)}
            panels["A", p, "M50", 8, "E1"] = {"PRE": vals}
        rows, _ = summary._summaries(panels, {}, True)
        equal, = [r for r in rows if r["parent"] == "equal"]
        self.assertEqual((equal["roots"], equal["ci95_low"], equal["ci95_high"]), (16, 0., 0.))


if __name__ == "__main__":
    unittest.main()
