"""Exercise concurrent frozen training and AUTH_MAIN-only final evaluation scheduling."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from sr_rule_mechanism.runtime import queue
from sr_rule_speed import phase16, phase24
from sr_rule_speed.phase16_test import fixture as phase16_fixture
from sr_rule_speed.phase8_test import CHILD


def fixture(root):
    plan = phase16_fixture(root)
    prior_ids = [row["id"] for row, _, _ in phase16.phase_entries(plan)]
    queue.write_json(root / "phase16/COMPLETE.json", dict(status="COMPLETE", done_ids=prior_ids))
    for task in prior_ids:
        if not (task.startswith("train/") and task.endswith("/16")):
            continue
        cell = task[6:-3]
        path = root / "paths" / cell / "step-016/COMMIT.json"
        queue.write_json(path, {"step":16})
        path.with_name("state.pt").touch()
        queue.write_json(root / "queue/done" / queue.key(task), dict(
            id=task, receipt=str(path), sha256=queue.validate_receipt(path)))
        for step in (18, 20, 22, 24):
            prior, task = task, f"train/{cell}/{step}"
            path = root / queue.key(task)
            plan.append(dict(id=task, deps=[prior], gpus=2, receipt=str(path),
                             argv=[sys.executable, "-c", CHILD, str(path)]))
    queue.write_json(root / "queue/plan.json", plan)
    return plan


WORKER = """
import time,sys
from pathlib import Path
from sr_rule_speed import phase24,phase24_test
from sr_rule_mechanism.runtime import queue
sleep=time.sleep
phase24.time.sleep=lambda _:sleep(.015)
original=phase24.phase_entries
def simulate(run,plan):
    entries=original(run,plan)
    for row,_,_ in entries:
        if row['id'].startswith('main24/'):
            path=Path(row['receipt'])
            path.parent.mkdir(exist_ok=True,parents=True)
            row['argv']=[sys.executable,'-c',phase24_test.CHILD,str(path)]
    return entries
phase24.phase_entries=simulate
phase24.finish=lambda run,rows:queue.write_json(run/'mock_complete.json',dict(ids=sorted(r['id'] for r,_,_ in rows)),freeze=True)
raise SystemExit(phase24.drain(Path(sys.argv[1])))
"""


class Phase24Test(unittest.TestCase):
    def test_resume_shards_share_six_devices(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            rows = phase24.phase_entries(root, fixture(root))
            jobs = [subprocess.Popen([sys.executable, "-c", WORKER, str(root)], env={
                **os.environ, "CUDA_VISIBLE_DEVICES":"0,1", "SLURM_JOB_ID":str(i)}) for i in range(3)]
            try:
                self.assertEqual([p.wait(timeout=30) for p in jobs], [0, 0, 0])
            finally:
                for p in jobs:
                    if p.poll() is None:
                        p.kill()
                        p.wait()
            ids = json.loads((root/"mock_complete.json").read_text())["ids"]
            self.assertEqual(len(ids), 72)
            self.assertFalse(any(s.startswith("evaluate/") for s in ids))
            receipts = {r["id"]: json.loads(Path(r["receipt"]).read_bytes()) for r, _, _ in rows}
            for row, _, _ in rows:
                rec = receipts[row["id"]]
                self.assertEqual(len(rec["cards"].split(",")),row["gpus"])
                dep, = row["deps"]
                if dep in receipts:
                    self.assertGreaterEqual(rec["start"], receipts[dep]["stop"])
            shards = [r for task, r in receipts.items() if task.startswith("main24/")]
            self.assertEqual(len(shards), 48)
            self.assertTrue(any(sum(a["start"] <= b["start"] < a["stop"] for a in shards) >= 4
                                for b in shards))

    def test_predecessors_and_shard_range(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            plan = fixture(root)
            phase24.check_predecessors(root, plan)
            rows = phase24.phase_entries(root, plan)
            shards = [r for r, _, _ in rows if r["id"].startswith("main24/A_TIES/b1/r1/M50/")]
            self.assertEqual([r["argv"][-1] for r in shards], list(map(str, range(8))))
            self.assertEqual({tuple(r["deps"]) for r in shards}, {("train/A_TIES/b1/r1/M50/24",)})
            path = root / "paths/A_TIES/b1/r1/M50/step-016/COMMIT.json"
            path.write_text("{}")
            with self.assertRaises(ValueError):
                phase24.check_predecessors(root, plan)


if __name__ == "__main__":
    unittest.main()
