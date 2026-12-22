"""Offline Slurm transitions. These tests never invoke a real scheduler."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from . import continuation as c
from .common import PLAN, read
from .registry import graph


@unittest.skipUnless((PLAN / "config/runs.csv").is_file(), "set SRRF_PLAN")
class ContinuationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.jobs = graph()
        self.initial = {k for k, j in self.jobs.items() if j["phase"] == "P0"}
        self.early = {k for k, j in self.jobs.items() if j["phase"] <= "P2"}
        self.submit, self.report = Mock(), Mock()
        for ctx in (
            patch.multiple(
                c,
                Q=self.root,
                RUN=self.root,
                submit=self.submit,
                update=Mock(),
                schedule=self.report,
            ),
            patch.dict(os.environ, SLURM_JOB_ID="101"),
        ):
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_restart_and_resource_replenishment(self):
        self.assertFalse(c.maintain(self.jobs, set(), set()))
        self.submit.assert_not_called()
        self.assertFalse(c.maintain(self.jobs, self.initial, set()))
        self.submit.assert_called_once_with(full=True)
        c.maintain(self.jobs, self.initial, set())
        self.submit.assert_called_once()
        self.assertTrue(c.maintain(self.jobs, self.early, set()))
        self.assertEqual(self.submit.call_count, 2)
        self.assertEqual(read(self.root / "P2_STATUS.json")["updates"], 640)
        self.report.assert_called_once_with("P2")
        c.maintain(self.jobs, set(self.jobs), set())
        self.report.assert_called_with("FINAL")
        self.assertEqual(self.submit.call_count, 2)

    def test_failure_isolation(self):
        key = "update-A_b0_M50_pre00_TRUE"
        blocked = c.blocked_units(self.jobs, {key})
        self.assertIn("update-A_b0_M50_pre00_PX0", blocked)
        self.assertNotIn("update-A_b1_M50_pre00_PX0", blocked)
        self.assertTrue(c.snapshot(self.jobs, self.early - blocked, {key})[1])
        self.assertFalse(c.snapshot(self.jobs, set(), self.initial)[0])
        self.assertFalse(c.snapshot(self.jobs, set(), self.initial)[2])

    def test_parallel_work_does_not_publish_early_or_change_p2_counts(self):
        diagnostics = {k for k in self.early if self.jobs[k]["cards"] == 1}
        done = self.early - diagnostics
        _, milestone, ready, _ = c.snapshot(self.jobs, done, set())
        self.assertFalse(milestone)
        self.assertIn("train-A_b0_F62-02", ready)
        self.assertNotIn("train-A_b0_F62_48-26", ready)
        self.assertTrue(ready & diagnostics)
        done.add("train-A_b0_F62-02")
        self.assertFalse(c.maintain(self.jobs, done, set()))
        self.report.assert_not_called()
        self.assertFalse((self.root / "P2_STATUS.json").exists())
        self.assertTrue(c.maintain(self.jobs, done | diagnostics, set()))
        self.report.assert_called_once_with("P2")
        self.assertEqual(read(self.root / "P2_STATUS.json")["updates"], 640)

    def test_walltime_and_rpc_retry(self):
        with (
            patch.object(
                c.subprocess,
                "run",
                side_effect=[Mock(returncode=1, stderr="busy"), Mock(returncode=0)],
            ) as run,
            patch.object(c.time, "sleep"),
        ):
            c.requeue("101", "walltime")
            self.assertEqual(run.call_count, 2)
            self.assertEqual(run.call_args.args[0], ["scontrol", "requeue", "101"])
            self.assertEqual(read(self.root / "restarts/101.json")[0]["reason"], "walltime")

    def test_no_resubmit_loop_on_repeated_crash(self):
        with patch.object(c.subprocess, "run", return_value=Mock(returncode=0)) as run:
            c.requeue("101", "controller")
            c.requeue("101", "controller")
            with self.assertRaises(RuntimeError):
                c.requeue("101", "controller")
            self.assertEqual(run.call_count, 2)
