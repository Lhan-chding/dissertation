"""Verify resume admission, scheduling scope and completion with concurrent workers."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from sr_rule_mechanism.runtime import queue
from sr_rule_speed import phase16
from sr_rule_speed.phase8_test import CHILD, fixture as phase8_fixture


def fixture(root):
    plan = phase8_fixture(root)
    done_ids = [row["id"] for row, _, _ in phase16.phase8.phase_entries(plan)]
    queue.write_json(root / "phase8/COMPLETE.json", dict(status="COMPLETE", done_ids=done_ids))
    for row in list(plan):
        task = row["id"]
        if not task.startswith("train/") or not task.endswith("/08"):
            continue
        cell = task[len("train/"):-len("/08")]
        path = root / "paths" / cell / "step-008/COMMIT.json"
        queue.write_json(path, {"step":8})
        path.with_name("state.pt").touch()
        queue.write_json(root / "queue/done" / queue.key(task), dict(
            id=task, receipt=str(path), sha256=queue.validate_receipt(path)))
        for op, step in [("train", n) for n in [10, 12, 14, 16]] + [("evaluate", 16)]:
            previous = task
            task = f"{op}/{cell}/{step}"
            receipt = root / queue.key(task)
            plan.append(dict(id=task, deps=[previous], receipt=str(receipt), gpus=2 if op=="train" else 1,
                             argv=[sys.executable, "-c", CHILD, str(receipt)]))
    queue.write_json(root / "queue/plan.json", plan)
    return plan


WORKER = """import time,sys
from pathlib import Path
from sr_rule_speed import phase16
sleep=time.sleep
phase16.time.sleep=lambda _:sleep(.015)
def finish(run,rows):
    from sr_rule_mechanism.runtime import queue
    queue.write_json(run/'mock_complete.json', dict(ids=sorted(row['id'] for row,_,_ in rows)),freeze=True)
phase16.finish=finish
raise SystemExit(phase16.drain(Path(sys.argv[1])))"""


class Phase16Test(unittest.TestCase):
    def test_independent_workers_resume_and_produce_only_scoped_receipts(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            plan = fixture(root)
            jobs = [subprocess.Popen([sys.executable, "-c", WORKER, str(root)],
                                     env={**os.environ, "CUDA_VISIBLE_DEVICES":"0,1", "SLURM_JOB_ID":str(i)})
                    for i in range(3)]
            try:
                self.assertEqual([p.wait(timeout=20) for p in jobs], [0, 0, 0])
            finally:
                for p in jobs:
                    if p.poll() is None:
                        p.kill()
                        p.wait()
            scope = set(json.loads((root/"mock_complete.json").read_text())["ids"])
            self.assertEqual(len(scope), 30)
            timings = []
            for row in plan:
                if row["id"] in scope:
                    rec = json.loads(Path(row["receipt"]).read_text())
                    self.assertEqual(len(rec["cards"].split(",")), row["gpus"])
                    if row["gpus"] == 2:
                        timings.append(rec)
                else:
                    self.assertFalse(Path(row["receipt"]).exists())
            self.assertEqual(len(timings), 24)
            self.assertTrue(any(sum(x["start"]<=r["start"]<x["stop"] for x in timings)==3 for r in timings))

    def test_reject_changed_start_and_dependency(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            plan = fixture(root)
            phase16.check_predecessors(root, plan)
            path = root/"paths/A_TIES/b0/r1/M50/step-008/COMMIT.json"
            path.write_text('{"step":7}')
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                phase16.check_predecessors(root, plan)
            plan[-1]["deps"] = []
            with self.assertRaisesRegex(ValueError, "dependency"):
                phase16.phase_entries(plan)


if __name__ == "__main__":
    unittest.main()
