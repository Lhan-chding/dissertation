"""CPU regressions for the D3 chart evidence audit."""

import json
import unittest
from fractions import Fraction

from .dev96 import evidence
from .g8_evidence import diagnose, summarize


class Parser:
    parse_object = staticmethod(json.loads)
    exact = staticmethod(Fraction)
    _bindings = staticmethod(lambda entries: entries)


ROW = dict(
    authority="C",
    variant="D3",
    key="test",
    root_id="root",
    private=dict(
        query=dict(selected_categories=list("ab"), aggregate="sum"),
        world=dict(categories=list("ab"), series=dict(Alpha=[60, 72])),
        values=dict(C=dict(a=12, b=18), R=dict(a=60, b=54), T=dict(a=30, b=84)),
    ),
)


def sample(cells, operands=(60, 54), source="R", grammar=1):
    text = json.dumps(
        dict(
            evidence=[dict(category=k, series=s, value=v) for k, s, v in cells],
            bindings=[dict(category=k, operand=v) for k, v in zip("ab", operands, strict=True)],
            answer=0 if source == "INVALID" else sum(operands),
        )
    )
    score = dict(
        key=ROW["key"],
        draw=0,
        projections={s: dict(V=1, certificate_grammar=grammar) for s in "RT"},
        source=source,
        target=int(source == "C"),
        json_valid=1,
        **evidence(ROW, text, Parser),
    )
    return diagnose(ROW, text, score, Parser)


class EvidenceAuditTests(unittest.TestCase):
    def test_incomplete_reasons_overlap(self):
        match = sample([("a", "Beta", 60), ("b", "Beta", 84)])
        missing = sample([("a", "Beta", 12)])
        misread = sample([("a", "Beta", 24), ("b", "ReportBeta", 54)])
        bad = sample([("a", "Beta", "no"), ("b", "Beta", 18)], grammar=0)
        summary = summarize([match, missing, misread, bad])
        self.assertEqual(summary["incomplete"], 4)
        self.assertEqual(
            summary["reasons"],
            dict(
                missing_beta=2,
                missing_category=1,
                wrong_series=2,
                alpha_as_beta=1,
                R_as_beta=1,
                T_as_beta=1,
                report_as_beta=1,
                other_misread=1,
                protocol=1,
            ),
        )

    def test_complete_but_wrong_source_and_mixed_operands(self):
        right = [("a", "Beta", 12), ("b", "Beta", "36/2")]
        report = sample(right)
        mixed = sample(right, (12, 84), "MIXED")
        correct = sample(right, (12, 18), "C")
        summary = summarize([report, mixed, correct])
        self.assertEqual(summary["complete_wrong_sources"], dict(R=1, MIXED=1))
        self.assertEqual(summary["complete_wrong_cells"]["destination"], dict(R=2, C=1, T=1))
        self.assertEqual(summary["all_cells"]["not_bound"], 3)
        self.assertEqual(summary["all_cells"]["not_bound_distinct_root_category"], 2)
        self.assertEqual(summary["all_cells"]["not_bound_by_category"], dict(a=1, b=2))

    def test_duplicate_and_absent_beta(self):
        dup = sample([("a", "Beta", 12), ("a", "Beta", 12), ("b", "Beta", 18)])
        absent = sample([("a", "ReportBeta", 60)])
        summary = summarize([dup, absent])
        self.assertEqual(summary["incomplete"], 1)
        self.assertEqual(summary["reasons"], dict(protocol=1))
        self.assertEqual(summary["all_cells"]["correct_ever"], 2)
        self.assertEqual(summary["all_cells"]["correct_once"], 1)

    def test_unparseable_binding_is_unknown(self):
        bad = sample([("a", "Beta", 12), ("b", "Beta", 18)], ("x", "x"), "INVALID")
        summary = summarize([bad])
        self.assertEqual(summary["all_cells"]["unresolved"], 2)
        self.assertEqual(summary["all_cells"]["not_bound"], 0)
        self.assertEqual(summary["complete_wrong_sources"], dict(INVALID=1))
