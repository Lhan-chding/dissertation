"""Queue transition, frozen scope and partial reporting regressions."""

import fcntl
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from . import continuation, dispatch, morning, transition
from .common import PLAN, save
from .delivery import check_scope
from .registry import graph
from .scheduling import generalization, optional, priority_group, scoped_jobs
from .transition import reservations, reserve


@unittest.skipUnless((PLAN / "config/runs.csv").is_file(), "set SRRF_PLAN")
class SchedulingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.jobs = graph()
        self.done = {k for k, j in self.jobs.items() if j["cards"] == 2 and j["phase"] <= "P2"}
        self.deferred = {k for k, j in self.jobs.items() if optional(j)}
        self.policy = self.root / "SCHEDULING.json"
        save(self.policy, dict(policy="H2_E1", deferred=sorted(self.deferred)))

    def test_h2_and_e1_first_with_cross_lane_backfill(self):
        for lane in range(4):
            order = sorted(self.jobs.items(), key=lambda item: dispatch.priority(item, lane))
            ready = list(dispatch.candidates(order, self.done, set(), 1, lane))
            groups = [priority_group(j) for k, j in ready]
            sizes = Counter(groups)
            self.assertEqual([sizes[i] for i in range(3)], [24, 168, 168])
            expected = [1, 2, 0, 3, 4] if lane == 3 else [0, 1, 2, 3, 4]
            self.assertEqual(groups, sorted(groups, key=expected.index))
            h2 = [j for k, j in ready if priority_group(j) == 0]
            self.assertEqual([j["shard"] for j in h2], sorted([0, 1, 2, 3] * 6))
            self.assertEqual(len({(j["row"]["parent"], j["row"]["arm"]) for j in h2[:6]}), 6)

    def test_reduced_scope_does_not_fake_completions_or_stall_p3(self):
        jobs = scoped_jobs(self.jobs, self.root)
        self.assertEqual(len(self.deferred), 40)
        self.assertEqual(sum(generalization(j) for j in jobs.values()), 12)
        early = {k for k, j in jobs.items() if j["phase"] <= "P2"}
        self.assertTrue(continuation.snapshot(jobs, early, set())[1])
        self.assertFalse(continuation.snapshot(self.jobs, early, set())[1])
        save(self.policy, dict(policy="H2_E1", deferred=["eval-MAIN2-A_b0_J_BI-24-0"]))
        with self.assertRaises(ValueError):
            scoped_jobs(self.jobs, self.root)

    def test_pair48_only_reserves_other_main_shards_while_both_cards_are_needed(self):
        targets = sorted(transition.PAIR48)
        self.assertEqual(len(targets), 16)
        save(self.root / "plan.json", self.jobs)
        (self.root / "locks").mkdir()
        held = {}
        self.addCleanup(reserve, held, set(), self.root / "locks")
        lane = "lhan-srrf-gpu-2"
        with patch.multiple(transition, Q=self.root, RUN=self.root, _pair_locks=held):
            transition.reserve_pair48(targets[0], lane)
            self.assertFalse(held)
            for key in targets:
                for dep in self.jobs[key]["deps"]:
                    save(self.root / "done" / (dep + ".json"), {})
            transition.reserve_pair48(targets[0], "lhan-srrf-gpu-1")
            transition.reserve_pair48("eval-MAIN2-A_b0_D25-24-0", lane)
            self.assertFalse(held)
            transition.reserve_pair48(targets[0], lane)
            self.assertEqual(
                set(held), {k for k in self.jobs if k.startswith("eval-MAIN2-")} - set(targets)
            )
            reserve(held, set(), self.root / "locks")
            for key in targets[:-2]:
                save(self.root / "done" / (key + ".json"), {})
            transition.reserve_pair48(targets[-1], lane)
            self.assertFalse(held)

    def test_transition_does_not_block_core_or_steal_running_locks(self):
        remaining = {k for k, j in self.jobs.items() if j["phase"] <= "P2"} - self.done
        wanted = reservations(self.jobs, remaining, self.deferred)
        self.assertEqual({priority_group(self.jobs[k]) for k in remaining - wanted}, {0, 1, 2})
        after_e1 = {k for k in remaining if priority_group(self.jobs[k]) >= 3}
        main = after_e1 - reservations(self.jobs, after_e1, self.deferred)
        self.assertEqual(len(main), 168)
        self.assertTrue(all(k.startswith("eval-MAIN2-") for k in main))
        tail = after_e1 - main | set(sorted(main)[:7])
        self.assertTrue(
            any(
                k.startswith("eval-DEV-")
                for k in tail - reservations(self.jobs, tail, self.deferred)
            )
        )
        self.assertEqual(reservations(self.jobs, self.deferred, self.deferred), self.deferred)
        held = {}
        one = {next(iter(wanted))}
        with (self.root / next(iter(one))).open("a+") as worker:
            fcntl.flock(worker, fcntl.LOCK_EX)
            reserve(held, one, self.root)
            self.assertFalse(held)
        reserve(held, one, self.root)
        self.assertEqual(set(held), one)
        peer = {}
        reserve(peer, one, self.root)
        self.assertEqual(set(peer), one)
        reserve(peer, set(), self.root)
        reserve(held, set(), self.root)

    def test_morning_order_on_cached_workers_and_expiry(self):
        order = morning.targets()
        for cards, names in order.items():
            self.assertEqual(len(names), len(set(names)))
            for key in names:
                self.assertEqual(self.jobs[key]["cards"], cards)
        done = self.done | {"train-A_b0_MZERO_L_48-48", "train-A_b0_D100-08"}
        held, wave = morning.reservations(self.jobs, order, done, set(), set())
        self.assertEqual(wave[2], ["train-A_b0_I25-02", "train-A_b0_I75-02"])
        self.assertEqual(wave[1], ["eval-DEV-A_b0_MZERO_L_48-48-0"])
        self.assertIn("train-A_b0_D100-10", held)
        busy = {wave[2][0], wave[1][0]}
        held, wave = morning.reservations(self.jobs, order, done, set(), busy)
        self.assertFalse(busy & held)
        self.assertEqual(wave[1], ["eval-MAIN2-A_b0_MZERO_L_48-48-0"])
        for lane in (0, 1, 2):
            first = min(wave[2], key=lambda k: dispatch.priority((k, self.jobs[k]), lane))
            self.assertEqual(first, "train-A_b0_I75-02")
        busy.update(wave[1])
        held, wave = morning.reservations(self.jobs, order, done, set(), busy)
        self.assertEqual(wave[1], ["eval-DEV-A_b0_D100-08-0"])
        done.update(order[1] + order[2])
        self.assertFalse(morning.reservations(self.jobs, order, done, set(), set())[0])
        request = self.root / "morning.json"
        save(request, {"until": 0})
        with (
            patch.object(morning, "REQUEST", request),
            patch.object(morning.subprocess, "Popen") as popen,
        ):
            morning.launch()
            popen.assert_not_called()

    def test_morning_cutoff_releases_locks_without_marking_tasks_complete(self):
        request = self.root / "morning.json"
        save(request, {"until": 200})
        save(self.root / "plan.json", self.jobs)
        for sub in ("locks", "done", "failed"):
            (self.root / sub).mkdir()
        lower = self.root / "locks/train-A_b0_I00-02"
        first = self.root / "locks/train-A_b0_I25-02"
        clock = [100]

        def expire(_delay):
            with lower.open("a+") as later, first.open("a+") as early:
                with self.assertRaises(BlockingIOError):
                    fcntl.flock(later, fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(early, fcntl.LOCK_EX | fcntl.LOCK_NB)
            clock[0] = 200

        with (
            patch.multiple(morning, Q=self.root, RUN=self.root, REQUEST=request),
            patch.dict(morning.os.environ, SLURM_JOB_ID="102"),
            patch.object(morning, "time") as timer,
        ):
            timer.time.side_effect = lambda: clock[0]
            timer.sleep.side_effect = expire
            morning.run()
            timer.sleep.assert_called_once()
        with lower.open("a+") as later:
            fcntl.flock(later, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.assertFalse(list((self.root / "done").iterdir()))

    def test_scoped_delivery_checks_missing_identities_and_budget(self):
        missing = [dict(self.jobs[k]["row"], status="incomplete") for k in self.deferred]
        for r in missing:
            r["step"] = int(r["step"])
        summary = dict(
            endpoints=missing,
            complete_endpoints=690 - len(missing),
            answers=206720 - sum(int(r["answers"]) for r in missing),
        )
        check_scope(summary, self.jobs, self.root)
        # A legacy allocation can finish a deferred shard during the handover.
        extra = missing.pop()
        summary["complete_endpoints"] += 1
        with self.assertRaises(ValueError):
            check_scope(summary, self.jobs, self.root)
        summary["answers"] += int(extra["answers"])
        check_scope(summary, self.jobs, self.root)
        missing[0]["panel"] = "MAIN2"
        with self.assertRaises(ValueError):
            check_scope(summary, self.jobs, self.root)

    def test_scoped_milestone_is_not_full_delivery(self):
        jobs = scoped_jobs(self.jobs, self.root)
        save(self.root / "P2_DELIVERY.json", {})
        with (
            patch.multiple(continuation, RUN=self.root, Q=self.root),
            patch.dict(continuation.os.environ, SLURM_JOB_ID="101"),
            patch.object(continuation, "update"),
            patch.object(continuation, "schedule") as schedule,
        ):
            continuation.maintain(jobs, set(jobs), set())
            schedule.assert_called_once_with("SCOPED")
