"""CPU-only regression checks for feedback training inputs."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import inputs


def chart_case():
    names = list("ABCDEFGH")
    world = dict(
        categories=names,
        series=dict(Alpha=[10, 10, 11, 12, 13, 14, 15, 16], Beta=list(range(20, 28))),
    )
    return dict(
        task_name="A_TIES",
        authority="list",
        task=dict(
            world=world, boundary=["A", "B"], query=dict(k=1, aggregate="sum", direction="smallest")
        ),
        gold=dict(selected=["B"], answer="21", bindings={"B": "21"}),
        audit=dict(list_order=list("BACDEFGH")),
        orders=dict(conflict_order=list("BACDEFGH"), placebo_order=list("ABDCEFGH")),
    )


class InputsTest(unittest.TestCase):
    def test_disagreement_requires_distinct_answers_and_correct_authority(self):
        c = chart_case()
        inputs.check_case(c, "D")
        c["authority"] = "chart"
        with self.assertRaisesRegex(ValueError, "authorized"):
            inputs.check_case(c, "D")
        c["task"]["world"]["series"]["Beta"][1] = 20
        with self.assertRaisesRegex(ValueError, "disagreement"):
            inputs.check_case(c, "D")

    def test_placebo_preserves_boundary_and_all_three_distances(self):
        c = chart_case()
        c["gold"] = dict(selected=["A"], answer="20", bindings={"A": 20})
        c["audit"]["list_order"] = c["orders"]["placebo_order"]
        inputs.check_case(c, "P")
        with self.assertRaisesRegex(ValueError, "axis"):
            inputs.check_case(c, "E")
        for wrong in ("HGFEDCBA", "ABEDCFGH", "ABCDEFGH"):
            c["orders"]["placebo_order"] = c["audit"]["list_order"] = list(wrong)
            with self.assertRaises(ValueError):
                inputs.check_case(c, "P")
        self.assertEqual(inputs.distances("ABCD", "CADB"), (4, 3, 6))

    def test_report_requires_same_sign_unequal_deltas_and_exact_mean(self):
        names = list("ABCDEFGH")
        beta = list(range(20, 28))
        report = dict(zip(names, beta, strict=True))
        report.update(A=21, B=24)
        t = dict(
            world=dict(categories=names, series=dict(Beta=beta)),
            delta_sign=1,
            report_beta=report,
            query=dict(selected_categories=["A", "B"], aggregate="mean"),
        )
        c = dict(
            task_name="B_VALUES",
            task=t,
            authority="report",
            gold=dict(selected=["A", "B"], answer="45/2", bindings={"A": "21", "B": "24"}),
        )
        inputs.check_case(c, "D")
        for b in (22, 21, 19):
            report["B"] = b
            with self.assertRaisesRegex(ValueError, "deltas"):
                inputs.check_case(c, "D")

    def test_rejects_strings_for_zero_and_tampered_images(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(inputs, "RUN", Path(tmp).resolve()):
            image = inputs.RUN / "images/chart"
            image.parent.mkdir()
            image.write_bytes(b"original")
            design = inputs.RUN / "training_design"
            rel = "groups/a/s01.jsonl"
            path = design / rel
            path.parent.mkdir(parents=True)
            batch = [
                dict(
                    slot=i,
                    run_id="a",
                    step=1,
                    request_ids=list(range(i * 8, i * 8 + 8)),
                    policy_keep=0,
                    kl_keep=1,
                    image_file=str(image),
                    image_sha256=inputs.sha(image),
                )
                for i in range(16)
            ]

            def save():
                path.write_text("".join(json.dumps(g) + "\n" for g in batch))
                (design / "manifest.json").write_text(
                    json.dumps({"step_files": {rel: inputs.sha(path)}})
                )

            save()
            self.assertEqual(inputs.training_groups("a", 1), batch)
            batch[-1]["policy_keep"] = "0"
            save()
            with self.assertRaises(ValueError):
                inputs.training_groups("a", 1)
            batch[-1]["policy_keep"] = 0
            save()
            image.write_bytes(b"tampered")
            with self.assertRaises(ValueError):
                inputs.training_groups("a", 1)
            with self.assertRaises(ValueError):
                inputs.training_groups("b", 1)


if __name__ == "__main__":
    unittest.main()
