"""CPU-only tests with the DEV96 kit and original DEV on disk."""

import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest.mock import patch

from . import dev96 as d
from .dev96_report import old_scores, paired


class Parser:
    parse_object = staticmethod(json.loads)
    exact = staticmethod(Fraction)
    _bindings = staticmethod(lambda x: x)


class EvidenceTests(unittest.TestCase):
    def test_cells_are_separate_from_bindings(self):
        row = {
            "private": {
                "query": {"selected_categories": ["a", "b"], "aggregate": "mean"},
                "values": {"C": {"a": 2, "b": 5}},
            }
        }
        cells = [
            dict(category=k, series="Beta", value=v) for k, v in zip("ab", (2, 5), strict=True)
        ]
        for explicit, present, complete in [
            (cells, 1, 1),
            (cells[:1], 1, 0),
            ([], 0, 0),
            (cells + cells[:1], 1, 0),
            ([dict(x, series="ReportBeta") for x in cells], 0, 0),
            ([dict(x, value=3) for x in cells], 1, 0),
        ]:
            obj = dict(
                evidence=explicit,
                bindings=[dict(category=k, operand=v) for k, v in zip("ab", (2, 5), strict=True)],
                answer="7/2",
            )
            value = d.evidence(row, json.dumps(obj), Parser)
            self.assertEqual(
                (value["evidence_C_present"], value["evidence_C_complete"]), (present, complete)
            )
            self.assertEqual(value["answer_matches_operands"], 1)
        self.assertFalse(d.evidence(row, "{", Parser)["evidence_parseable"])

    def test_archive_and_pairs(self):
        refs = [dict(root_id=i, seeds=["1"], key=str(i), order="TR") for i in range(32)]
        compact = [
            [[0, 0, 1, 0, 1, 0, 0, 0, "R"], int(i < 29), "C" if i == 0 else "T", int(i < 26)]
            for i in range(32)
        ]
        records, old = old_scores(refs, compact)
        self.assertEqual(paired(records, old)["loss"], 29)
        records[31]["target"] = records[0]["target"] = 1
        result = paired(records, old)
        self.assertEqual([result[k] for k in ("both", "gain", "loss", "neither")], [1, 1, 28, 2])
        compact[1][0][0] = True
        with self.assertRaises(ValueError):
            old_scores(refs, compact)

    def test_immutable(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "test.json"
            d.stable(path, [1])
            with self.assertRaises(ValueError):
                d.stable(path, [2])


@unittest.skipUnless((d.KIT / "data/reference32.jsonl").exists(), "requires isolated DEV96 kit")
class PanelTests(unittest.TestCase):
    def test_fixed_contrasts(self):
        refs, jobs = d.schedule()
        self.assertEqual(len(jobs), 224)
        pair = {
            x["root_id"]: x
            for x in d.read_rows(d.OLD / "data/dev_pair.jsonl")
            if x["authority"] == "C"
        }
        for ref in refs:
            group = {x["condition"]: x for x in jobs if x["root_id"] == ref["root_id"]}
            self.assertEqual(set(group), set(d.VIEWS))
            self.assertEqual({x["seeds"][0] for x in group.values()}, {ref["seeds"][0]})
            self.assertEqual(
                group["D1"]["prompt"],
                ref["prompt"].replace("Use ReportBeta for cells of the requested report. ", ""),
            )
            lines = pair[ref["root_id"]]["prompt"].splitlines()
            for k, expected in [("V1", [2]), ("V2", [6]), ("V3", [2, 3])]:
                text = group[k]["prompt"].splitlines()
                self.assertEqual(
                    [i for i, (a, b) in enumerate(zip(lines, text, strict=True)) if a != b],
                    expected,
                )
            self.assertEqual(
                group["V4"]["prompt"].splitlines()[3:5], ref["prompt"].splitlines()[3:5]
            )
            self.assertEqual(group["V4"]["prompt"].splitlines()[5:], lines[4:])
            with self.assertRaises(ValueError):
                d.ladder(dict(pair[ref["root_id"]], seeds=["0"]), ref)

    def test_bad_cache(self):
        ref = d.schedule()[0][0]
        with patch.object(d, "validate_raw"), self.assertRaises((KeyError, ValueError)):
            d.check_raw(ref, {"input_routing": {}}, d.M50, "fake", d.KIT)
