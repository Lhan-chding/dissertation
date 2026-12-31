import json
import unittest
from pathlib import Path

from . import g8_tables, retained, retained_report
from .g8_report import transition


class RetainedTests(unittest.TestCase):
    @unittest.skipUnless(Path("kit/data/dev.jsonl").is_file(), "requires original material")
    def test_original_lines(self):
        def panel(f):
            with Path("kit/data", f + ".jsonl").open() as s:
                return {(r["root_id"], r["authority"]): r for r in map(json.loads, s)}

        d2 = panel("dev_pair")
        for (root, a), triple in panel("dev").items():
            pair = d2[root, "C" if a == "T" else a]
            x = retained.extend(pair, triple)
            lines = x["prompt"].splitlines()
            self.assertEqual(lines[1], (triple if a == "T" else pair)["prompt"].splitlines()[1])
            self.assertEqual(lines[3 + triple["order"].index("R")], pair["prompt"].splitlines()[3])
            self.assertEqual(x["private"], triple["private"])
            with self.assertRaises(ValueError):
                retained.extend(dict(pair, image_sha256="wrong"), triple)

    def test_paired(self):
        self.assertEqual(retained_report.diff([(1, 0)] * 20 + [(0, 1)] * 12)["delta_pp"], -25)
        a = {i: {"z": int(i < 8)} for i in range(32)}
        b = {i: {"z": int(i > 28)} for i in range(32)}
        r = transition(a, b, "z")
        self.assertEqual((len(r["gain"]), len(r["loss"])), (3, 8))

    def test_all_orders_same_world(self):
        scores = []
        for arm in ("START", "M50"):
            for i in range(32):
                for c in ("D2", "RT", "TR"):
                    for role in "CR" if c == "D2" else "CRT":
                        hit = int(
                            role != "C" or (arm == "M50" and (c == "D2" or (i < 16) == (c == "RT")))
                        )
                        scores.append(
                            dict(
                                arm=arm,
                                root_id=i,
                                condition=c,
                                authority=role,
                                source=role if hit else "R",
                                target=hit,
                                J_train=hit,
                                J_eval=hit,
                                S=1,
                                A=hit,
                                json_valid=1,
                                truncated=0,
                                evidence_C_present=1,
                                evidence_C_complete=hit,
                            )
                        )
        table = g8_tables.order_counts(scores)
        self.assertEqual(table["M50"]["C"]["same_C"], 0)
        self.assertEqual(table["START"]["C"]["same_R"], 32)
        for row in scores:
            if row["arm"] == "START" and row["authority"] == "C" and row["condition"] == "TR":
                row["source"] = "T"
        self.assertEqual(g8_tables.order_counts(scores)["START"]["C"]["first"], 32)
        result = retained_report.summarize(scores)
        m = result["counts"]["M50"]
        self.assertEqual(
            (m["RT"]["joint"]["Q"], m["TR"]["joint"]["Q"], m["both"]["Q"]), (16, 16, 0)
        )
        self.assertEqual(result["paired"]["D2"]["Q"]["gain"], 32)
        with self.assertRaises(ValueError):
            retained_report.summarize(scores[:-1] + scores[:1])
