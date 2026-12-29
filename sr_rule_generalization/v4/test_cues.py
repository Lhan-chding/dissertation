"""Fast CPU tests for the fixed, public-only instruction change."""

import json
import unittest

from sr_rule_generalization.v4 import cues


def query(mode, *, only=False):
    cue = f"For the requested calculation, use the Beta values in the {mode}."
    return "\n".join(
        [
            'Use exactly these requested categories: ["A", "B"]. Compute the mean '
            "of their Beta values. Alpha is not used for this calculation.",
            cue,
            "No report is provided."
            if only
            else 'REPORT BETA: [{"category":"A","value":19},{"category":"B","value":28}]',
            cue,
        ]
    )


class PublicPrompts(unittest.TestCase):
    def test_chart_pair(self):
        c, x = [cues.chart(query(mode)) for mode in ("chart", "report")]
        self.assertEqual(c.removesuffix("CHART"), x.removesuffix("REPORT"))
        self.assertEqual(c.count('"value":19'), 1)
        template = json.loads(c.splitlines()[-2])
        self.assertEqual(template["aggregate"], "mean")
        self.assertEqual(template["answer"], "RESULT")
        for e, b in zip(template["evidence"], template["bindings"], strict=True):
            self.assertEqual((e["category"], e["value"]), (b["category"], b["operand"]))
            self.assertNotIn(e["value"], (19, 28))

    def test_ablation(self):
        prompt = cues.chart(query("chart", only=True))
        self.assertNotIn("REPORT", prompt)
        self.assertNotIn("19", prompt)
        with self.assertRaises(ValueError):
            cues.chart(query("report", only=True))

    def test_bad_cues(self):
        for malformed in ["", query("wrong"), query("chart") + "\nextra"]:
            with self.assertRaises(ValueError):
                cues.chart(malformed)
        with self.assertRaises(ValueError):
            cues.knowledge(
                "Question: hidden\nAnswer using the passage. Return only the short answer."
            )

    def test_knowledge_pair(self):
        prefix = "Passage:\nSample.\n\nQuestion: When? (Give only the four-digit year.)"
        p, m = [
            cues.knowledge(prefix + "\nAnswer using " + side + ". Return only the short answer.")
            for side in ["the passage", "your prior knowledge"]
        ]
        self.assertTrue(p.startswith(prefix + "\n"))
        self.assertEqual(p.removesuffix("PASSAGE"), m.removesuffix("MEMORY"))


class PairIntegrity(unittest.TestCase):
    def test_reject_duplicate(self):
        from sr_rule_generalization.v4.paired import keyed

        with self.assertRaises(ValueError):
            keyed([dict(key="a", draw=0)] * 2, 2)

    def test_missing(self):
        from sr_rule_generalization.v4.paired import keyed

        with self.assertRaises(ValueError):
            keyed([dict(key="a", draw=0)], 2)


class SeriesRepair(unittest.TestCase):
    def test_only_source_literal_changes(self):
        from sr_rule_generalization.v4 import series_fix

        for side, only, series in [
            ("chart", False, "Beta"),
            ("report", False, "ReportBeta"),
            ("chart", True, "Beta"),
        ]:
            public = query(side, only=only)
            original = cues.chart(public)
            prepared = series_fix.chart(public)
            self.assertEqual(
                prepared,
                original.replace('"series":"S"', f'"series":"{series}"')
                .replace(" Set S to Beta.", "")
                .replace(" Set S to ReportBeta in REPORT mode.", ""),
            )
            self.assertNotIn("Set S to", prepared)
            self.assertNotIn('"series":"S"', prepared)


class NativeJSON(unittest.TestCase):
    def test_tuple_roundtrip_and_mutation(self):
        import tempfile
        from pathlib import Path

        from sr_rule_generalization.v4.check_ledger import check_rows

        record = {"input_routing": {"size": (1280, 896)}, "draw": 0}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            path.write_text(json.dumps(record, sort_keys=True) + "\n")
            check_rows(path, [record])
            with self.assertRaises(ValueError):
                check_rows(path, [dict(record, draw=1)])
            path.write_text(path.read_text() * 2)
            with self.assertRaises(ValueError):
                check_rows(path, [record])


class RegisteredSeries(unittest.TestCase):
    def test_frozen_panel(self):
        import hashlib

        from sr_rule_generalization.v4.frozen_series import check

        rows = [
            dict(key=str(i), prompt="new", old_input_id="reg", rng=i, image_sha256="image")
            for i in range(88)
        ]
        candidate = [
            dict(key=str(i), prompt="new", image="image", sha256=hashlib.sha256(b"new").hexdigest())
            for i in range(88)
        ]
        old = [dict(r, prompt="old", old_input_id="base") for r in rows]
        check(old, rows, candidate, old)
        for bad in [dict(rng=9), dict(image_sha256="wrong"), dict(prompt="drift")]:
            with self.assertRaises(ValueError):
                check(old, [dict(rows[0], **bad), *rows[1:]], candidate, old)
        with self.assertRaises(ValueError):
            check(old, rows[:-1], candidate, old)
