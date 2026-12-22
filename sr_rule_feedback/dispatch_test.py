"""Dependency, recovery, and resource regressions for the fixed study."""

import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from . import dispatch, registry, submit
from .cache import eligible
from .common import PLAN, save


@unittest.skipUnless((PLAN / "config/runs.csv").is_file(), "set SRRF_PLAN to the study package")
class ScheduleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.graph = registry.graph()
        cls.replays = {key for key, j in cls.graph.items() if j["op"] == "replay"}

    def test_full_budget_and_topology(self):
        jobs = self.graph
        self.assertEqual(len(jobs), 1930)
        self.assertEqual(sum(eligible(j) for j in jobs.values()), 52)
        self.assertEqual(
            Counter(j["phase"] for j in jobs.values() if j["op"] == "train"),
            dict(P1=144, P2=176, P3=168, P4=120),
        )
        done = set()
        for _ in range(100):
            ready = set(k for k, j in jobs.items() if set(j["deps"]) <= done and k not in done)
            if not ready:
                break
            done |= ready
        self.assertEqual(done, jobs.keys())

    def test_real_branches(self):
        jobs = self.graph
        self.assertEqual(jobs["train-B_b0_EARLY-10"]["args"][1], 9)
        self.assertEqual(jobs["train-A_b1_F62_48-26"]["deps"], ["train-A_b1_F62-24"])
        self.assertEqual(jobs["eval-DEV-B_b1_C100-12-0"]["deps"], ["restore-B_b1_C100-14"])
        self.assertEqual(jobs["update-B_b1_M50_pre06_TRUE"]["deps"], ["restore-B_b1_M50-6"])
        self.assertIn("update-B_b1_M50_pre06_TRUE", jobs["update-B_b1_M50_pre06_X_OFF"]["deps"])
        self.assertEqual(jobs["measure-B_b1_M50_pre06_X_OFF"]["state"], "B_b1_M50_pre06_X_OFF")
        self.assertEqual(jobs["eval-MAIN2-A_b0_M50_48-48-3"]["deps"], ["train-A_b0_M50_48-48"])

    def test_replay_and_per_path_dependencies(self):
        order = sorted(self.graph.items(), key=lambda x: dispatch.priority(x, 0))

        def allowed(done, n):
            return dict(dispatch.candidates(order, done, set(), n, 0))

        self.assertEqual(set(allowed(set(), 2)), self.replays)
        self.assertFalse(allowed(set(), 1))
        self.assertTrue(all(j["cards"] == 1 for j in allowed(self.replays, 1).values()))
        self.assertIn("train-A_b0_P_ON-02", allowed(self.replays, 2))
        self.assertNotIn("train-A_b0_P_ON-04", allowed(self.replays, 2))
        self.assertIn("train-A_b0_F62-02", allowed(self.replays, 2))
        self.assertNotIn("train-A_b0_F62_48-26", allowed(self.replays, 2))
        self.assertIn("train-A_b0_F62_48-26", allowed(self.replays | {"train-A_b0_F62-24"}, 2))

    def test_early_seventh_card_only_evaluates_matched_immutable_history(self):
        order = list(self.graph.items())
        passed = {"replay-B_b1_M50"}
        early = dict(dispatch.candidates(order, passed, set(), 1, 3))
        self.assertEqual(set(early), {f"eval-MAIN2-B_b1_M50-24-{i}" for i in range(4)})
        self.assertFalse(dict(dispatch.candidates(order, passed, set(), 1, 0)))
        self.assertFalse(dict(dispatch.candidates(order, set(), set(), 1, 3)))

    def test_parallel_training_and_continuation_order(self):
        done = {k for k, j in self.graph.items() if j["phase"] <= "P2" and j["cards"] == 2}
        order = sorted(self.graph.items(), key=lambda item: dispatch.priority(item, 1))

        def ready(cards):
            return [k for k, _ in dispatch.candidates(order, done, set(), cards, 1)]

        self.assertEqual(ready(2)[:2], ["train-A_b0_F62-02", "train-A_b1_F62-02"])
        self.assertNotIn("train-A_b0_F62-02", ready(1))
        self.assertNotIn("train-A_b0_F62_48-26", ready(2))
        for step in range(2, 25, 2):
            key = f"train-A_b0_F62-{step:02d}"
            self.assertEqual(ready(2)[0], key)
            done.add(key)
        self.assertEqual(ready(2)[:2], ["train-A_b1_F62-02", "train-A_b0_F62_48-26"])
        self.assertNotIn("train-A_b1_F62_48-26", ready(2))
        self.assertIn("eval-MAIN2-A_b0_F62-24-0", ready(1))
        self.assertNotIn("eval-MAIN2-A_b0_F62_48-48-0", ready(1))
        self.assertLess(
            ready(1).index("eval-MAIN2-A_b0_D50-24-0"),
            ready(1).index("eval-DEV-A_b0_D50-24-0"),
        )
        done.update(k for k in self.graph if k.startswith("train-A_") and "_F62" in k)
        self.assertEqual(ready(2)[0], "train-A_b0_D25-02")
        order = sorted(self.graph.items(), key=lambda item: dispatch.priority(item, 2))
        self.assertEqual(ready(2)[0], "train-A_b0_M50_48-26")

    def test_all_registered_paths_reachable_with_diagnostics_outstanding(self):
        done = set(self.replays)
        order = sorted(self.graph.items(), key=lambda item: dispatch.priority(item, 0))
        # Hold back all one-card diagnostics while completing the training graph.
        for _ in range(100):
            ready = {k for k, j in dispatch.candidates(order, done, set(), 2, 0) if j["cards"] == 2}
            if not ready:
                break
            done.update(ready)
        self.assertEqual(done, {k for k, j in self.graph.items() if j["cards"] == 2})

    def test_retry_prefers_another_host_without_bypassing_replay(self):
        retry = "replay-A_b1_M50"
        other = "replay-B_b0_M50"
        done = self.replays - {retry, other}
        order = list(self.graph.items())
        eligible = list(dispatch.candidates(order, done, set(), 2, 0))
        with (
            tempfile.TemporaryDirectory() as td,
            patch.object(dispatch, "Q", Path(td)),
            patch.object(dispatch.time, "time", return_value=200) as clock,
        ):
            save(Path(td) / "failures" / f"{retry}.123.json", dict(host="node-a", end=150))
            local = dispatch.route_retries(eligible, "node-a")
            remote = dispatch.route_retries(eligible, "node-b")
            self.assertEqual([k for k, _ in local], [other, retry])
            self.assertEqual([k for k, _ in remote], [retry, other])
            self.assertEqual(dispatch.route_retries(local[1:], "node-a"), local[1:])
            isolated = dispatch.candidates(order, done, {retry}, 2, 0)
            self.assertEqual(dispatch.route_retries(isolated, "node-b"), local[:1])
            clock.return_value = 5600
            self.assertEqual(dispatch.route_retries(eligible, "node-a"), remote)

    def test_slurm_replenishment(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as td:
            root = Path(td)
            queue = root / "queue"
            save(root / "DESIGN_FREEZE.json", {})
            save(queue / "plan.json", self.graph)
            for name in self.replays:
                save(queue / "done" / (name + ".json"), {})
            listing = f"{submit.PREFIX}0|{root.parent}|gres/gpu:pro6000:2|{submit.QOS}|344\n"
            with (
                patch.object(submit, "RUN", root),
                patch.object(submit, "Q", queue),
                patch.object(submit.subprocess, "check_output", return_value=listing),
                patch.object(submit.subprocess, "run") as sbatch,
            ):
                sbatch.side_effect = [
                    unittest.mock.Mock(returncode=0, stdout=str(i)) for i in range(3)
                ]
                self.assertEqual(len(submit.submit(full=True)), 4)
                commands = [c.args[0] for c in sbatch.call_args_list]
                self.assertEqual(
                    ["--exclude=gpu-pro6000-11" in cmd for cmd in commands], [True, True, False]
                )
                self.assertEqual(
                    [next(x for x in c if x.startswith("--gres=")) for c in commands],
                    ["--gres=gpu:pro6000:2"] * 2 + ["--gres=gpu:pro6000:1"],
                )
