"""CPU checks for the pilot scoring bridge, with the original server bundle."""

import json
import os
import unittest
from fractions import Fraction
from pathlib import Path

from sr_rule_gemma_pilot import oracle


@unittest.skipUnless(os.environ.get("SR_GEMMA_KIT"), "Requires cluster kit and scorer")
class NativeScoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = Path(os.environ.get("SR_GEMMA_KIT", ".")) / "locked/data"
        with (data / "pilot.jsonl").open(encoding="utf8") as stream:
            cls.rows = [json.loads(line) for line in stream]
        with (data / "B_scorer_check.jsonl").open(encoding="utf8") as stream:
            cls.pairs = [json.loads(line) for line in stream]

    def test_cpu_regression(self):
        proof = oracle.regression(self.pairs)
        self.assertEqual(proof["passed"], 182)
        self.assertTrue(proof["cpu_only"])
        json.dumps(proof, allow_nan=False)

    def test_required_series(self):
        for i, pair in enumerate(self.pairs):
            result = oracle.score(pair, pair["raw"], i)
            report = result["evidence_units"]["ReportBeta"]
            self.assertEqual((result["c_strict"], result["J_train"]), (1, i))
            self.assertEqual(report["correct"], 3 * i)
            self.assertEqual(len(report["missing"]), 3 * (1 - i))

    def test_alpha_counts(self):
        row = next(x for x in self.rows if x["task"] == "A")
        obj = oracle._fixture(row["private_case"])
        missing = obj["evidence"].pop(0)
        wrong, duplicate = obj["evidence"][:2]
        wrong["value"] += 1
        obj["evidence"].append(duplicate)
        result = oracle.score(row, dict(full_text=json.dumps(obj), finish_reason="balanced"), 0)
        self.assertEqual((result["J_train"], result["c_strict"]), (0, 1))
        self.assertEqual(
            result["evidence_units"]["Alpha"],
            dict(
                required=8,
                reported=7,
                correct=5,
                missing=[missing["category"]],
                wrong=[wrong["category"]],
                invalid=[duplicate["category"]],
            ),
        )
        json.dumps(result, allow_nan=False)

    def test_exact_fraction(self):
        row = next(
            x
            for x in self.rows
            if x["task"] == "B" and Fraction(x["private_case"]["gold"]["answer"]).denominator == 3
        )
        obj = oracle._fixture(row["private_case"])
        obj["answer"] = round(float(Fraction(obj["answer"])), 5)
        result = oracle.score(row, dict(full_text=json.dumps(obj), finish_reason="balanced"), 0)
        self.assertEqual((result["A"], result["J_train"], result["c_strict"]), (0, 0, 1))
        self.assertEqual(result["answer_denominator"], 3)

    def test_binding_does_not_define_reward(self):
        # Change only the target field of a valid CPU control. Native J is based
        # on the answer and certificate, independently from S/B diagnostics.
        row = next(x for x in self.rows if x["task"] == "B" and x["block"] == "DEV")
        obj = oracle._fixture(row["private_case"])
        obj["bindings"][0]["operand"] += 1
        result = oracle.score(row, dict(full_text=json.dumps(obj), finish_reason="balanced"), 0)
        self.assertEqual((result["B"], result["J_train"], result["c_strict"]), (0, 1, 0))

    def test_unparseable_answer(self):
        for task in "AB":
            row = next(x for x in self.rows if x["task"] == task)
            result = oracle.score(row, dict(full_text='{"evidence":[', finish_reason="length"), 0)
            self.assertFalse(result["evidence_parseable"])
            for series in result["evidence_units"].values():
                self.assertEqual(series["reported"], 0)
                self.assertEqual(series["required"], len(series["missing"]))
            json.dumps(result, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
