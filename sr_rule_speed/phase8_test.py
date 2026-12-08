"""Exercise the six-chain scoped scheduler with real cross-process filesystem locks."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from sr_rule_mechanism.runtime import queue
from sr_rule_speed.phase8 import phase_entries


CHILD = """import os, sys, time, json
from pathlib import Path
receipt = Path(sys.argv[1])
started = time.monotonic()
time.sleep(0.12)
with receipt.open('x') as file:
    json.dump(dict(start=started, stop=time.monotonic(), cards=os.environ['CUDA_VISIBLE_DEVICES'],
                   job=os.environ['SLURM_JOB_ID']), file)"""
WORKER = """import sys,time
from pathlib import Path
from sr_rule_speed import phase8
sleep = time.sleep
phase8.time.sleep = lambda _: sleep(0.015)
phase8.write_report = lambda root: root/'phase8/results.json'
raise SystemExit(phase8.drain(Path(sys.argv[1])))"""


def fixture(run):
    plan = []
    for parent in ("b0", "b1"):
        for arm in ("C100", "M50", "MZERO_L"):
            previous = None
            for op, step in [("train", s) for s in (2, 4, 6, 8)] + [("evaluate", 8)]:
                name = f"{op}/A_TIES/{parent}/r1/{arm}/{step:02d}"
                receipt = str(run / queue.key(name))
                plan.append(dict(id=name, deps=[previous] if previous else [], receipt=receipt,
                                 gpus=1 if op == "evaluate" else 2, argv=[sys.executable, "-c", CHILD, receipt]))
                previous = name
    plan.append(dict(id="train/A_TIES/b0/r2/C100/02", deps=[], receipt=str(run / "outside"),
                     argv=[sys.executable, "-c", "raise Exception('out of scope')"]))
    (run / "queue/logs").mkdir(parents=True)
    queue.write_json(run / "queue/plan.json", plan)
    return plan


def worker(run, number):
    return subprocess.Popen([sys.executable, "-c", WORKER, str(run)],
                            env={**os.environ, "SLURM_JOB_ID":str(number), "CUDA_VISIBLE_DEVICES":"0,1"})


class Phase8Test(unittest.TestCase):
    def test_dependencies_closed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan = fixture(root)
            rows = phase_entries(plan)
            self.assertEqual(len(rows), 30)
            plan[1]["deps"] = [plan[-1]["id"]]
            with self.assertRaises(ValueError):
                phase_entries(plan)

    def test_parallel_workers_share_checkpoints_and_stop_at_eight(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan = fixture(root)
            completed = plan[0]
            queue.write_json(root / "queue/done" / queue.key(completed["id"]), dict(id=completed["id"]))
            procs = [worker(root, i) for i in range(3)]
            try:
                self.assertEqual([proc.wait(timeout=30) for proc in procs], [0, 0, 0])
            finally:
                for proc in procs:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
            self.assertFalse(Path(completed["receipt"]).exists())
            self.assertFalse(Path(plan[-1]["receipt"]).exists())
            result = json.loads((root / "phase8/COMPLETE.json").read_text())
            self.assertEqual(len(result["done_ids"]), 30)
            jobs = {}
            for row in plan[1:-1]:
                receipt = json.loads(Path(row["receipt"]).read_text())
                self.assertEqual(len(receipt["cards"].split(",")), row["gpus"])
                if row["id"].startswith("train/"):
                    jobs.setdefault(receipt["job"], []).append(receipt)
                if row["deps"] and row["deps"] != [completed["id"]]:
                    prev = json.loads((root / queue.key(row["deps"][0])).read_text())
                    self.assertLessEqual(prev["stop"], receipt["start"])
            self.assertEqual(len(jobs), 3)
            overlapping = max(sum(r["start"] <= t < r["stop"] for group in jobs.values() for r in group)
                              for group in jobs.values() for t in [r["start"] for r in group])
            self.assertEqual(overlapping, 3)
            self.assertEqual(worker(root, 4).wait(timeout=10), 0)

    def test_retries_persist_and_omit_final_completion_on_failure(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            plan = fixture(root)
            failed = plan[0]
            failed["argv"] = [sys.executable, "-c", "raise SystemExit(2)"]
            queue.write_json(root / "queue/plan.json", plan)
            self.assertEqual(worker(root, 0).wait(timeout=30), 1)
            tag = queue.key(failed["id"])
            self.assertTrue((root / "queue/failed" / tag).exists())
            self.assertEqual(queue.names(root / "queue/errors" / tag), {"1", "2"})
            self.assertFalse((root / "phase8/COMPLETE.json").exists())


if __name__ == "__main__":
    unittest.main()
