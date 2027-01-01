import io
import json
import os
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from . import m50_queue as q


class QueueTests(TestCase):
    def test_preflight_retry_excludes_even_an_intent_in_this_shard(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            state = root / "queue"
            state.mkdir()
            job = next(j for j in q.jobs() if j.name == "r3-ONE-dev-2")
            log = state / f"{job.name}.log"
            raw = root / "r3/eval/raw/ONE"
            (raw / "001").mkdir(parents=True)
            (raw / "001/complete.json").write_text("{}")
            with patch.object(q, "ROOT", root), patch.object(q, "STATE", state):
                log.write_text("ValueError: Changed policy\n")
                self.assertFalse(q.admission_failure(job))
                log.write_text("ValueError: Expected idle A100\n")
                self.assertTrue(q.admission_failure(job))
                (raw / "006").mkdir()
                (raw / "006/intent.json").write_text("{}")
                self.assertFalse(q.admission_failure(job))

    def test_resume_keeps_successes_and_preserves_failed_attempt(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            state = root / "queue"
            state.mkdir()
            train, _, shard = list(q.jobs(full=True))[:3]
            plan = [train, shard]
            with (
                patch.object(q, "ROOT", root),
                patch.object(q, "STATE", state),
                redirect_stdout(io.StringIO()),
            ):
                q.save("plan", jobs=[vars(j) for j in plan], max_gpu=q.MAX_GPU)
                q.save(train.name + ".ok", rc=0, outputs=train.outputs)
                q.save(shard.name + ".failed", rc=1, missing=shard.outputs)
                log = state / f"{shard.name}.log"
                log.write_text("ValueError: Need idle A100\n")
                with self.assertRaisesRegex(RuntimeError, "No terminated"):
                    q.resume_plan(plan)
                q.save("FAILED", error="Incomplete DAG")
                with self.assertRaisesRegex(RuntimeError, "Changed job plan"):
                    q.resume_plan([train])
                with self.assertRaisesRegex(RuntimeError, "Inconsistent receipt"):
                    q.resume_plan(plan)
                out = root / train.outputs[0]
                out.parent.mkdir(parents=True)
                out.write_text("{}")
                self.assertEqual(q.resume_plan(plan), {train.name})
                self.assertTrue((state / f"{train.name}.ok.json").exists())
                self.assertFalse(log.exists())
                self.assertEqual(
                    next(state.glob("incident-*/*.log")).read_text(), "ValueError: Need idle A100\n"
                )

    def test_training_retry_requires_empty_branch(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            train = next(q.jobs(full=True))
            (root / f"{train.name}.log").write_text("ValueError: GPU is no longer free\n")
            with patch.object(q, "ROOT", root), patch.object(q, "STATE", root):
                self.assertTrue(q.admission_failure(train))
                (root / "r1/ONE/rollout-005").mkdir(parents=True)
                self.assertFalse(q.admission_failure(train))

    def test_busy_and_reserved_cards(self):
        cards = [[str(i), "NVIDIA A100-SXM4-80GB", "0", f"uuid{i}"] for i in range(8)]
        cards[1][2] = "128"
        with (
            patch.object(q, "query", side_effect=[cards, [["uuid0", str(os.getpid())]]]),
            patch.object(Path, "stat", return_value=Mock(st_uid=os.getuid())),
        ):
            self.assertEqual(q.idle({"2", "3"}), ["4", "5"])

    def simulate(self, failure=None, full=False):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            state = root / "queue"
            state.mkdir()
            started = []

            def start(j, cards):
                self.assertTrue(all((state / f"{k}.ok.json").is_file() for k in j.needs))
                self.assertNotIn(j.name, started)
                self.assertEqual(len(cards), j.cards)
                started.append(j.name)
                if j.name != failure:
                    for dest in j.outputs:
                        (root / dest).parent.mkdir(exist_ok=True, parents=True)
                        (root / dest).write_text("{}")
                proc = Mock(pid=1)
                proc.poll.side_effect = [None, 0]
                return proc, cards

            def wait(_):
                status = json.loads((state / "status.json").read_text())
                ids = [i for r in status["running"].values() for i in r["cards"]]
                self.assertEqual(len(ids), len(set(ids)))
                self.assertLessEqual(len(ids), 5)

            with (
                patch.object(q, "ROOT", root),
                patch.object(q, "STATE", state),
                patch.object(q, "await_shared"),
                patch.object(q, "await_four"),
                patch.object(q, "start", side_effect=start),
                patch.object(q, "idle", side_effect=lambda used: sorted(set("01234") - used)),
                patch.object(q.time, "sleep", side_effect=wait),
                redirect_stdout(io.StringIO()),
            ):
                if failure:
                    with self.assertRaisesRegex(RuntimeError, "Incomplete DAG"):
                        q.supervise(full)
                    self.assertTrue((state / f"{failure}.failed.json").exists())
                    self.assertFalse((state / "COMPLETE.json").exists())
                else:
                    q.supervise(full)
                    self.assertEqual(
                        json.loads((state / "COMPLETE.json").read_text())["jobs"],
                        34 if full else 35,
                    )
            return started

    def test_three_runs_and_summary(self):
        started = self.simulate()
        self.assertEqual(len(started), 35)
        self.assertEqual(started[-1], "summary")

    def test_missing_receipt_blocks_only_dependents(self):
        started = self.simulate("r1-ONE")
        self.assertNotIn("r1-ONE-dev-1", started)
        self.assertNotIn("r1-report", started)
        self.assertIn("r3-report", started)
        self.assertNotIn("summary", started)

    def test_full_only_continues_existing_branches(self):
        jobs = list(q.jobs(True))
        self.assertTrue(all(j.args[0].startswith("sr_rule_multisource.m50_full") for j in jobs))
        self.assertEqual(sum(j.cards == 2 for j in jobs), 6)
        self.assertEqual(sum(j.cards == 1 for j in jobs), 24)
        self.assertEqual(self.simulate(full=True)[-1], "summary")
        self.assertNotIn("r2-report", self.simulate("r2-BI", full=True))

    def test_await_four_requires_all_six_restore_receipts(self):
        with TemporaryDirectory() as folder, patch.object(q, "save"):
            root = Path(folder)
            (root / "queue").mkdir()
            (root / "queue/COMPLETE.json").write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "Missing restored parent"):
                q.await_four(root)
            for rep in (1, 2, 3):
                for arm in ("ONE", "BI"):
                    d = root / f"r{rep}" / arm
                    d.mkdir(parents=True)
                    (d / "RESTORED.json").write_text("{}")
            q.await_four(root)
