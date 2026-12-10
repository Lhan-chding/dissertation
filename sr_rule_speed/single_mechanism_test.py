"""Single-repeat scope and paired sample integrity of the mechanism analysis."""
import csv
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from sr_rule_speed import single_mechanism as mechanism


class MechanismTest(unittest.TestCase):
    def test_scope_and_same_start(self):
        states = mechanism.trajectories()
        self.assertEqual(sum(s[0] == "new" for s in states.values()), 42)
        self.assertEqual(sum(s[0] == "legacy" for s in states.values()), 14)
        self.assertTrue(all("/r1/" in job or job.endswith("/START") for job in states if "/new/" in job))
        job = "probe/new/A_TIES/b1/r1/M50/24"
        start = states[job][-1]
        pairs = [(s, f"{s}-{i}", a) for s in mechanism.STRUCTURES for i in range(32) for a in ("chart", "list")]
        panels = {name: {key: dict.fromkeys(mechanism.METRICS, value) for key in pairs}
                  for name, value in ((start, 2.), (job, -3.))}
        rows = mechanism.e0_rows({k: states[k] for k in panels}, panels)
        row = next(r for r in rows if r["checkpoint"] == job and r["structure"] == "ALL")
        self.assertAlmostEqual(row["delta_start"], -5.)
        self.assertAlmostEqual(row["ci95_high"], -5.)
        del panels[job][pairs[0]]
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            mechanism.e0_rows({k: states[k] for k in panels}, panels)

    def test_free_unknown_retained_and_modes_matched(self):
        panels = {"probe/new/b0/START": {}}
        job = next(iter(panels))
        records = []
        for auth in ("chart", "list"):
            for i in range(32):
                root = str(i)
                panels[job]["stratum", root, auth] = dict(source_M=0., exec_M=0.)
                for mode in ("natural", "forced_chart", "forced_list"):
                    success = (i == 0 and mode == "natural") or (i == 1 and mode == "forced_chart")
                    score = None if i == 2 else int(success)
                    records.append(dict(checkpoint=job, root=root, authority=auth, mode=mode,
                        split="PROBE_CONFIRM", finish_reason="eos", c_known=score is not None,
                        behavior_class="other_or_unknown", S=score, A=0, B=0, J_eval=0))
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            target = out / "probe_free.parquet"
            pq.write_table(pa.Table.from_pylist(records), target)
            mechanism.behavior(out, panels)
            with (out / "probe_free_behavior.csv").open() as stream:
                result = next(r for r in csv.DictReader(stream) if r["mode"] == "forced_chart")
            self.assertEqual([int(result[k]) for k in ("roots", "unknown", "gained_S", "lost_S")], [32, 1, 1, 1])
            pq.write_table(pa.Table.from_pylist(records[:-1]), target)
            with self.assertRaisesRegex(ValueError, "Incomplete paired"):
                mechanism.behavior(out, panels)


if __name__ == "__main__":
    unittest.main()
