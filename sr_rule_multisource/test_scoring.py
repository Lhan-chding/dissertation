"""Run with the frozen kit on PYTHONPATH and SRRM_BUNDLE pointing to SR-RULE."""

import json
import os
import unittest
from copy import deepcopy
from pathlib import Path

from sr_rule_mechanism.runtime import scorer
from sr_rule_multisource.scoring import _native, _validation_mode, score


def _example(row):
    p, authority = row["private"], row["authority"]
    selected = p["query"]["selected_categories"]
    source = p["values"][authority]
    series = "Beta" if authority == "C" else "ReportBeta"
    return dict(
        evidence=[dict(series=series, category=c, value=source[c]) for c in selected],
        selected=selected,
        bindings=[dict(category=c, operand=source[c]) for c in selected],
        aggregate=p["query"]["aggregate"],
        answer=p["answers"][authority],
    )


@unittest.skipUnless(os.environ.get("SRRM_BUNDLE"), "requires the original B scoring bundle")
class TestScoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import bridge

        cls.bundle = Path(os.environ["SRRM_BUNDLE"]).resolve(strict=True)
        cls.bridge = bridge
        data = Path(bridge.__file__).parent / "data"

        def panel(name):
            return list(map(json.loads, (data / f"{name}.jsonl").read_text().splitlines()))

        cls.dev = panel("dev")
        cls.pair = panel("dev_pair")
        cls.old = panel("B_scorer_check")
        cls.first = [row for row in panel("train") if row["step"] == 1]
        cls.d3 = {r["authority"]: r for r in cls.dev if r["root_id"] == cls.dev[0]["root_id"]}

    def evaluate(self, row, obj, finish="balanced", d3=None):
        text = obj if isinstance(obj, str) else json.dumps(obj)
        return score(row, text, finish, self.bundle, d3=d3)

    def test_old_b_examples(self):
        _, project = _native(self.bundle)
        self.assertEqual([r["expected"]["J_train"] for r in self.old], [0, 1])
        for row in self.old:
            case, raw = row["private_case"], row["raw"]
            args = raw["full_text"], case, raw["finish_reason"]
            result = project(*args)
            self.assertEqual(result, scorer.score_response(*args, bundle=self.bundle))
            self.assertEqual({k: result[k] for k in row["expected"]}, row["expected"])

    def test_pilot_oracles_and_native_equivalence(self):
        legacy = 0
        modes = set()
        for row in self.dev + self.pair + self.first:
            text = json.dumps(_example(row))
            d3 = next(
                (
                    r
                    for r in self.first
                    if r["variant"] == "D3"
                    and (r["root_id"], r["authority"]) == (row["root_id"], row["authority"])
                ),
                None,
            )
            result = self.evaluate(row, text, d3=d3)
            self.assertEqual((result["target"], result["J_train"], result["J_eval"]), (1, 1, 1))
            cases = dict(self.bridge.native_cases(row))
            expected = {"R"} if row["variant"] == "D2" else {"R", "T"}
            if row["authority"] != "C":
                expected = {row["authority"]}
            self.assertEqual(set(cases), expected)
            for name, case in cases.items():
                mode = result["validation"][name]
                modes.add(mode)
                if mode == "native":
                    legacy += 1
                    self.assertEqual(
                        result["projections"][name],
                        scorer.score_response(text, case, bundle=self.bundle),
                    )
        self.assertGreater(legacy, 0)
        self.assertEqual(modes, {"native", "b3_mixed_sign", "b3_constant_offset"})

    def test_report_switch_and_recovery(self):
        for source, other in ("RT", "TR"):
            obj = _example(self.d3[source])
            for role in (source, other, source):
                result = self.evaluate(self.d3[role], obj)
                self.assertEqual(result["source"], source)
                self.assertEqual((result["target"], result["J_train"]), (int(role == source),) * 2)

    def test_h_ties_and_replay(self):
        for row in self.first:
            if row["variant"] != "H" or row["authority"] == "C":
                continue
            d3 = next(
                r
                for r in self.first
                if r["variant"] == "D3"
                and (r["root_id"], r["authority"]) == (row["root_id"], row["authority"])
            )
            obj = _example(row)
            result = self.evaluate(row, obj, d3=d3)
            self.assertEqual((result["matches"], result["source"]), (["R", "T"], "SHARED"))
            self.assertEqual(
                list(result["h_replay"].values()), [result["projections"][row["authority"]]] * 3
            )
            self.assertEqual(result["h_replay"]["swapped"]["J_train"], 1)
            self.assertEqual(self.evaluate(row, obj, "eos", d3)["h_replay"]["d3"]["J_train"], 0)
            with self.assertRaises(ValueError):
                self.evaluate(row, obj)

    def test_chart_optional_report_requires_one_complete_projection(self):
        row = self.d3["C"]
        obj = _example(row)
        for source, other in ("RT", "TR"):
            evidence = _example(self.d3[source])["evidence"]
            joined = dict(obj, evidence=obj["evidence"] + evidence)
            result = self.evaluate(row, joined)
            self.assertEqual(result["J_train"], 1)
            self.assertEqual(result["projections"][source]["J_train"], 1)
            self.assertEqual(result["projections"][other]["J_train"], 0)
            joined["evidence"][-1] = _example(self.d3[other])["evidence"][-1]
            self.assertEqual(self.evaluate(row, joined)["J_train"], 0)

    def test_bindings_answer_and_evidence_are_independent(self):
        row = self.d3["R"]
        obj = _example(row)
        mixed = deepcopy(obj)
        mixed["bindings"][0] = _example(self.d3["T"])["bindings"][0]
        result = self.evaluate(row, mixed)
        self.assertEqual((result["source"], result["target"], result["J_train"]), ("MIXED", 0, 1))
        for bindings in (
            obj["bindings"][1:],
            obj["bindings"] * 2,
            obj["bindings"] + [dict(category="extra", operand=1)],
        ):
            result = self.evaluate(row, dict(obj, bindings=bindings))
            self.assertEqual((result["source"], result["target"]), ("OTHER", 0))
        result = self.evaluate(row, dict(obj, answer=0))
        self.assertEqual((result["target"], result["exact_final"], result["J_train"]), (1, 0, 0))
        for evidence in ([], _example(self.d3["T"])["evidence"]):
            result = self.evaluate(row, dict(obj, evidence=evidence))
            self.assertEqual(
                (result["target"], result["exact_final"], result["J_train"]), (1, 1, 0)
            )

    def test_native_number_parser_and_duplicate_keys(self):
        row = self.d3["C"]
        obj = _example(row)
        obj["answer"] = f"{int(obj['answer']) * 3}/3"
        self.assertEqual(self.evaluate(row, obj)["exact_final"], 1)
        for operand in (True, "1/0", "2 + 2", "1e1000"):
            obj["bindings"][0]["operand"] = operand
            result = self.evaluate(row, obj)
            self.assertEqual((result["source"], result["B"], result["J_train"]), ("INVALID", 0, 0))
            self.assertIsNone(result["projections"]["R"]["B"])
        duplicate = '{"answer":0,' + json.dumps(_example(row))[1:]
        result = self.evaluate(row, duplicate)
        self.assertEqual((result["json_valid"], result["target"], result["exact_final"]), (0, 0, 0))

    def test_completion(self):
        row = self.d3["T"]
        text = json.dumps(_example(row))
        eos = self.evaluate(row, text, "eos")
        self.assertEqual((eos["J_train"], eos["J_eval"], eos["target"]), (0, 1, 1))
        for raw in (text, text[:-1]):
            result = self.evaluate(row, raw, "length")
            self.assertEqual(
                (result["J_train"], result["J_eval"], result["source"]), (0, 0, "INVALID")
            )
            self.assertFalse(result["projections"]["T"]["B_known"])
            self.assertEqual(result["exact_final"], int(raw == text))

    def test_invalid_projection_rejected(self):
        _, case = next(self.bridge.native_cases(self.d3["R"]))
        task = case["task"]
        self.assertEqual(_validation_mode(task), "b3_mixed_sign")
        with self.assertRaises(ValueError):
            _validation_mode(dict(task, delta_sign=-task["delta_sign"]))
        with self.assertRaises(ValueError):
            _validation_mode(dict(task, report_beta=dict(task["report_beta"], Book=11)))
