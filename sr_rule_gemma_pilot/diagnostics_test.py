"""Tests use synthetic in-memory diagnostics only."""

import json
import unittest

from sr_rule_gemma_pilot import diagnostics as d


def group(rewards, hits):
    rows = [
        dict(
            draw=i,
            J_train=j,
            target=c,
            valid=1,
            truncated=0,
            sba=c,
            answer_error_given_SB=0,
            strict_without_reward=c * (1 - j),
            target_without_reward=c * (1 - j),
            reward_without_target=j * (1 - c),
        )
        for i, (j, c) in enumerate(zip(rewards, hits, strict=True))
    ]
    case = dict(task="A", key="A.M50.01.03", slot=3, root_id="a", authority="X", variant="D")
    return d.group_row(rows[::-1], case)


class DiagnosticsTest(unittest.TestCase):
    def test_alternate_evidence_is_source_specific_and_deduplicated(self):
        case = dict(
            task="B",
            authority="X",
            private_case=dict(task=dict(query=dict(selected_categories=["Lamp", "Bell"]))),
        )
        evidence = [dict(category="Lamp", series="Beta")] * 2 + [
            dict(category="Bell", series="ReportBeta"),
            dict(category="Other", series="Beta"),
        ]
        self.assertEqual(d.alternate_evidence(case, json.dumps(dict(evidence=evidence)), True), 1)
        self.assertIsNone(d.alternate_evidence(case, "{", False))

    def test_negative_and_target_constant(self):
        j = 4 * [0, 1]
        row = group(j, 4 * [1, 0])
        self.assertEqual(row["association"], -16)
        self.assertEqual(json.loads(row["A_raw"]), 4 * [-1, 1])
        row = group(j, 8 * [1])
        self.assertEqual(row["mixed_all_target"], 1)
        self.assertEqual(row["association"], 0)
        self.assertEqual(row["target_without_reward"], 4)
        for v, kind in ((0, "zero"), (1, "perfect")):
            row = group(8 * [v], j)
            self.assertEqual(row["kind"], kind)
            self.assertEqual(json.loads(row["A_raw"]), 8 * [0])
        with self.assertRaises(ValueError):
            group(j[:-1], j[:-1])

    def test_pair_controls_share_stream(self):
        g = group(8 * [0], 8 * [1])
        p = dict(g, key="A.P_ON.01.03", cell="XP", rewarded=4)
        meta = {
            row["key"]: dict(
                root_id="a",
                slot=3,
                image_sha256="same",
                group_seed="123",
                private_case=dict(orders=dict(shared_metrics=dict(kendall=10))),
            )
            for row in [g, p]
        }
        self.assertEqual(list(d.placebo_pairs([p], meta)), [])
        (pair,) = d.placebo_pairs([g, p], meta)
        self.assertEqual(pair["P_minus_D_rewarded"], 4)
        meta[p["key"]]["group_seed"] = "999"
        with self.assertRaises(ValueError):
            list(d.placebo_pairs([g, p], meta))

    def test_pairs_exclude_incomplete(self):
        c = dict(
            root="a",
            task="B",
            authority="C",
            key="0",
            source="X",
            stratum="k",
            target=0,
            sba=0,
            J_eval=0,
        )
        x = dict(c, authority="X", key="1", target=1)
        (pair,) = d.dev_pairs([x, c, dict(c, root="b")])
        self.assertEqual(pair["pattern"], "fixed_X")
        self.assertEqual(pair["both_target"], 0)

    def test_missing_is_separate_from_reading_errors(self):
        cell = dict(
            series="Beta",
            parseable=1,
            required=3,
            reported=2,
            correct=1,
            missing=1,
            wrong=1,
            invalid=0,
        )
        unreadable = dict(cell, parseable=0, reported=0, correct=0, missing=3, wrong=0)
        counts = d.evidence_counts([cell, unreadable])["Beta"]
        self.assertEqual(counts["recall"], 1 / 6)
        self.assertEqual(counts["missing_on_parseable"], 1)
        self.assertEqual(counts["wrong_among_numeric"], 0.5)
        self.assertIsNone(d.evidence_counts([unreadable])["Beta"]["wrong_among_numeric"])

    def test_concurrent_screen_failures(self):
        screen = dict(
            min_json_fraction=0.9,
            max_truncation_fraction=0.05,
            min_mixed_M50=4,
            min_mixed_per_D_side=1,
            min_positive_D_total=1,
        )
        signal = dict(all=dict(mixed=2), CD=dict(mixed=0, positive=0), XD=dict(mixed=2, positive=0))
        blocks = dict(G=dict(n=128, all=dict(valid=0.9, truncated=0.06), signal=signal))
        result = dict(missing_draws=48, technical_issues=["mask_test"], blocks=blocks)
        flags = d.review_flags(result, screen)
        self.assertEqual(
            flags,
            [
                "INCOMPLETE",
                "TECH_REVIEW",
                "G_FORMAT_REVIEW",
                "G_FEW_MIXED",
                "G_CD_NO_MIXED",
                "G_D_NO_POSITIVE",
            ],
        )


if __name__ == "__main__":
    unittest.main()
