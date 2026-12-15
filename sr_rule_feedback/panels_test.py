"""CPU regression checks for the model-facing and private sides of the panel freeze."""

import copy
import tempfile
import unittest
from collections import defaultdict
from pathlib import Path

from . import panels


class PanelTest(unittest.TestCase):
    def test_alias_oracle_and_code_switch(self):
        for task, alternative in panels.ALT.items():
            canonical = {"chart": "Use the first.", alternative: "Use the second."}
            pair = {}
            for side, source in [("C", "chart"), ("X", alternative)]:
                private = dict(
                    authority=source, task_name=panels.TASK[task], secret="private-test-marker"
                )
                public = dict(
                    prompt="Question. " + canonical[source] + " Format.",
                    image_file="chart.png",
                    image_sha256="7" * 64,
                    assistant_prefill="{",
                )
                pair[side] = panels._handle(public, private)
            original = copy.deepcopy(pair)
            for first in ("North", "South"):
                records = list(panels._aliases(task, pair, canonical, first))
                self.assertEqual(len(records), 8)
                aliases = defaultdict(dict)
                for panel, view, side, item, meta in records:
                    self.assertNotIn("private-test-marker", item["prompt"])
                    self.assertEqual(meta["first"], first)
                    expected = (
                        meta["north"]
                        if meta["code"] == "North"
                        else ("C" if meta["north"] == "X" else "X")
                    )
                    self.assertEqual(side, expected)
                    self.assertEqual(item["authority"], pair[expected]["authority"])
                    aliases[view][panel] = item
                    if panel == "ALIAS":
                        self.assertEqual(item["private_case"], pair[side]["private_case"])
                        self.assertTrue(item["prompt"].startswith("Question. " + first + " means "))
                        self.assertTrue(item["prompt"].endswith(" Format."))
                    else:
                        self.assertIsNone(item["image_file"])
                        self.assertEqual(item["assistant_prefill"], "")
                        self.assertNotIn("Format.", item["prompt"])
                self.assertEqual(len(aliases), 4)
                for joined in aliases.values():
                    definitions = joined["MAP_ONLY"]["prompt"].split(" Which source")[0]
                    self.assertIn(definitions, joined["ALIAS"]["prompt"])
            self.assertEqual(original, pair)

    def test_bridge_exact_substitution(self):
        tables = defaultdict(list)
        auth = "list"
        tpl = {auth: "New sentence."}
        public = dict(
            prompt="Question. " + panels.LEGACY[auth] + " Finish.",
            assistant_prefill="{",
            image_file="chart.png",
            image_sha256="3" * 64,
        )
        item = panels._handle(public, dict(authority=auth))
        args = tables, tpl, "r", "st", item, Path("."), [1, 2], "BRIDGE_96"
        panels._bridge(*args)
        a, b = tables["A", "BRIDGE_96"]
        self.assertEqual(a["seeds"], b["seeds"])
        self.assertEqual(a["materialized"]["prompt"], item["prompt"])
        self.assertEqual(b["materialized"]["prompt"], "Question. New sentence. Finish.")
        self.assertNotEqual(a["materialized"]["input_id"], b["materialized"]["input_id"])
        item["prompt"] += panels.LEGACY[auth]
        with self.assertRaises(ValueError):
            panels._bridge(*args)

    def test_authorized_oracle_not_just_final_answer(self):
        template = {"chart": "Chart.", "report": "Report."}
        world = dict(categories=["a", "b"], series=dict(Alpha=[42, 42], Beta=[1, 5]))
        task = dict(
            world=world,
            report_beta={"a": 2, "b": 7},
            query=dict(selected_categories=["a", "b"], aggregate="mean"),
            delta_sign=1,
        )
        pair = {
            s: dict(
                authority=a,
                assistant_prefill="{",
                task=task,
                prompt=template[a],
                gold=dict(selected=["a", "b"], bindings={"a": x, "b": y}, answer=z),
            )
            for s, a, x, y, z in [("C", "chart", 1, 5, "3"), ("X", "report", 2, 7, "9/2")]
        }
        panels._pair_check("B", pair, template)
        pair["X"]["gold"]["bindings"] = {"a": 7, "b": 2}
        with self.assertRaises(ValueError):
            panels._pair_check("B", pair, template)

    def test_tampered_panel_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            path = run / "panels/A_MAIN2.jsonl"
            path.parent.mkdir()
            panels.write(path, [dict(seeds=[19, 20])])
            (path.parent / "manifest.json").write_text(
                panels.encode({"files": {path.name: panels.sha(path)}})
            )
            draws = list(panels.requests(run, "A", "MAIN2"))
            self.assertEqual([(r["draw"], r["seed"]) for r in draws], [(0, 19), (1, 20)])
            path.write_text("{}\n")
            with self.assertRaises(ValueError):
                list(panels.requests(run, "A", "MAIN2"))


if __name__ == "__main__":
    unittest.main()
