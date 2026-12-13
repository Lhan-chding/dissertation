"""Check single-seed selection, cache gating, cooperative workers and receipts."""
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sr_rule_mechanism.runtime import queue
from sr_rule_speed import single_seed
from sr_rule_speed.phase8_test import CHILD


WORKER = """import sys,time
from pathlib import Path
from sr_rule_speed import single_seed as stage
from sr_rule_mechanism.runtime import queue
sleep = time.sleep
stage.time.sleep = lambda seconds:sleep(.015)
stage.entries = lambda run, plan:[(row,queue.key(row['id']),{queue.key(d) for d in row['deps']}) for row in plan]
raise SystemExit(stage.drain(Path(sys.argv[1])))"""


class SingleSeedTest(unittest.TestCase):
    def test_b_primary_pairs_precede_each_lane_and_preserve_backfill(self):
        primary = [f"evaluate/B_VALUES/{parent}/r1/{arm}/24"
                   for parent in ("b0", "b1") for arm in ("C100", "M50")]
        other = ["probe/post/11031/T0/08/0/ZERO", "evaluate/A_TIES/b1/r1/ALIGN/24",
                 "evaluate/B_VALUES/b0/r1/MZERO_L/24", "evaluate/B_VALUES/b1/r1/M50/08"]
        rows = [({"id": task}, queue.key(task), set()) for task in other + primary[::-1]]
        for lane in ("0", "1", "extra-0"):
            ordered = single_seed.lane_order(rows, "lhan-test-" + lane)
            expected = other[1:] + other[:1] if lane == "extra-0" else other
            self.assertEqual([row["id"] for row, _, _ in ordered], primary + expected)

    def test_cpu_submission_waits_for_gpu_completion_and_runs_once(self):
        with TemporaryDirectory() as name:
            run = Path(name) / "run"
            queue.write_json(run / "queue/submit_profile.json",
                             dict(account="rose", qos="teacher", partition="cluster02"))
            with patch.object(subprocess, "check_output", return_value="") as lookup, \
                    patch.object(subprocess, "run", return_value=subprocess.CompletedProcess(
                        [], 0, stdout="123\n", stderr="")) as submit:
                single_seed.submit_results_if_ready(run)
                lookup.assert_not_called()
                queue.write_json(run / "single_seed/GPU_COMPLETE.json", {"status":"COMPLETE"})
                single_seed.submit_results_if_ready(run)
                single_seed.submit_results_if_ready(run)
                submit.assert_called_once()
                self.assertEqual(json.loads((run / "single_seed/delivery_submission.json").read_bytes())["job"], "123")

    def test_replicates_and_shared_anchors(self):
        for tag in ("train/A_TIES/b1/r1/ALIGN/10", "train/B_VALUES/b0/r1/M50/08",
                    "evaluate/B_VALUES/b0/r0/START/00", "evaluate/A_TIES/b1/r1/PLACEBO/24",
                    "probe/new/b0/START", "probe/new/A_TIES/b1/r1/MZERO_L/08",
                    "e1/batch/11032/T0/08/75", "e1/update/11032/T0/08/75/TRUE",
                    "probe/legacy/11032/T1/08", "probe/post/11031/T0/08/0/ZERO"):
            self.assertTrue(single_seed.selected(tag), tag)
        for tag in ("train/B_VALUES/b0/r2/M50/08", "evaluate/A_TIES/b1/r3/ALIGN/16",
                    "probe/new/A_TIES/b1/r2/C100/02"):
            self.assertFalse(single_seed.selected(tag), tag)
        self.assertTrue(single_seed.needs_main_reuse("evaluate/A_TIES/b0/r1/C100/24"))
        for tag in ("evaluate/B_VALUES/b0/r1/C100/24","evaluate/A_TIES/b0/r1/ALIGN/24",
                    "evaluate/A_TIES/b0/r1/C100/16","train/A_TIES/b0/r1/C100/24"):
            self.assertFalse(single_seed.needs_main_reuse(tag), tag)

    def test_real_workers_import_dependencies_and_validated_completion(self):
        with TemporaryDirectory() as name:
            run = Path(name).resolve()
            (run / "queue/logs").mkdir(parents=True)
            tasks = []
            def add(task, size, deps=()):
                path = run / queue.key(task)
                tasks.append(dict(id=task, gpus=size, deps=list(deps), receipt=str(path),
                                  argv=[sys.executable, "-c", CHILD, str(path)]))
                return task
            train = add("train/A_TIES/b0/r1/ALIGN/02",2)
            e1 = add("e1/batch/11031/START/00/75",2)
            add("probe/new/A_TIES/b0/r1/ALIGN/02",1,[train])
            add("e1/update/11031/START/00/75/TRUE",2,[e1])
            reused = add("evaluate/A_TIES/b1/r1/C100/24",1)
            add("evaluate/B_VALUES/b0/r0/START/00",1)
            queue.write_json(run / "queue/plan.json", tasks)
            jobs = [subprocess.Popen([sys.executable, "-c", WORKER, str(run)],
                env=dict(os.environ, SLURM_JOB_ID=str(i), SLURM_JOB_NAME="lhan-test-"+lane,
                         CUDA_VISIBLE_DEVICES="0" if lane == "extra-0" else "0,1"))
                    for i,lane in enumerate(("0","1","extra-0"))]
            try:
                import time
                end = time.monotonic() + 15
                while time.monotonic()<end and len(queue.names(run/"queue/done"))<len(tasks)-1:
                    time.sleep(.05)
                self.assertEqual(len(queue.names(run/"queue/done")),len(tasks)-1)
                self.assertFalse((run/"queue/done"/queue.key(reused)).exists())
                queue.write_json(run/"single_seed/MAIN_REUSE.json",{"status":"COMPLETE"})
                self.assertEqual([proc.wait(timeout=15) for proc in jobs],[0,0,0])
            finally:
                for proc in jobs:
                    if proc.poll() is None:
                        proc.kill()
                        proc.wait()
            receipt=json.loads((run/"single_seed/GPU_COMPLETE.json").read_bytes())
            self.assertEqual(receipt["done_ids"],sorted(r["id"] for r in tasks))
            for row in tasks:
                rec=json.loads(Path(row["receipt"]).read_bytes())
                self.assertEqual(len(rec["cards"].split(",")),row["gpus"])
                for dep in row["deps"]:
                    self.assertGreaterEqual(rec["start"],json.loads((run/queue.key(dep)).read_bytes())["stop"])


if __name__=="__main__":
    unittest.main()
