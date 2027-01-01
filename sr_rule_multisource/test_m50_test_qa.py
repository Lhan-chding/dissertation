import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from . import m50_test_qa as qa


def make_row(*, t_values=(42, 54)):
    categories = list("ABCDEFGH")
    selected = categories[:2]
    cells = {
        a: dict(zip(categories, [*values, *([values[0]] * 6)], strict=True))
        for a, values in (("C", (12, 18)), ("R", (24, 30)), ("T", t_values))
    }

    def report(a):
        entries = [dict(category=c, value=v) for c, v in cells[a].items()]
        return qa.HEADINGS[a] + json.dumps(entries, separators=(",", ":"))

    prompt = [
        'Use exactly these requested categories: ["A", "B"]. Compute the mean of their Beta '
        "values. Alpha is not used for this calculation.",
        "For the requested calculation, use the Beta values in the report.",
        'Here, "the report" means REPORT BETA.',
        report("T"),
        report("R"),
        "x",
        "x",
        "Use cells from at most one report.",
        "x",
        "x",
        "x",
        "x",
    ]
    vec = {a: [v[c] for c in selected] for a, v in cells.items()}
    return dict(
        variant="D3",
        assistant_prefill="{",
        stratum="k2_mean",
        authority="R",
        order="TR",
        prompt="\n".join(prompt),
        private=dict(
            query=dict(k=2, aggregate="mean", selected_categories=selected),
            world=dict(categories=categories),
            values=cells,
            vectors=vec,
            answers={a: str(sum(v) // 2) for a, v in vec.items()},
        ),
    )


class AuditTests(TestCase):
    def test_independent_oracle(self):
        row = make_row()
        cells, answers = qa._facts(row, row["private"]["values"]["C"])
        self.assertEqual(answers, {"C": 15, "R": 27, "T": 48})
        with patch.object(qa, "score") as scorer:
            scorer.side_effect = [
                dict(
                    json_valid=1,
                    matches=[a],
                    source=a,
                    target=v,
                    exact_final=v,
                    J_eval=v,
                    J_train=v,
                )
                for a, v in (("C", 0), ("T", 0), ("R", 1))
            ]
            qa._certificates(row, cells, answers)
            replies = [json.loads(call.args[1]) for call in scorer.call_args_list]
            self.assertEqual([o["answer"] for o in replies], ["15", "48", "27"])
            self.assertEqual(
                [o["evidence"][0]["series"] for o in replies], ["Beta", "ReportBeta", "ReportBeta"]
            )

    def test_wrong_source_reward_blocks(self):
        row = make_row()
        with (
            patch.object(
                qa,
                "score",
                return_value=dict(
                    json_valid=1,
                    matches=["C"],
                    source="C",
                    target=0,
                    exact_final=0,
                    J_eval=1,
                    J_train=0,
                ),
            ),
            self.assertRaisesRegex(ValueError, "Incorrect oracle"),
        ):
            qa._certificates(row, *qa._facts(row, row["private"]["values"]["C"]))

    def test_reject_corruption_and_cancellation(self):
        row = make_row()
        chart = row["private"]["values"]["C"]
        for r in [
            dict(row, order="RT"),
            dict(row, authority="T"),
            dict(row, prompt=row["prompt"].replace('"value":42', '"value":60')),
            dict(row, prompt=row["prompt"].replace("the mean", "the sum")),
            make_row(t_values=(42, 12)),
        ]:
            with self.assertRaises(ValueError):
                qa._facts(r, chart)
        row["private"]["answers"]["T"] = "12"
        with self.assertRaises(ValueError):
            qa._facts(row, chart)

    def test_incomplete_panel(self):
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            qa.audit([], Path("."))
