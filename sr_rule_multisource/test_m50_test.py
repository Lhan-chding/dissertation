import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from . import m50_test as t


class FrozenDispatchTests(TestCase):
    def test_no_early_release(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            q = root / "queue"
            q.mkdir()
            self.assertFalse(t.parent_done(root))
            (q / "FAILED.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Training queue failed"):
                t.parent_done(root)

    def test_34_successes_required(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            q = root / "queue"
            q.mkdir()
            jobs = list(t.queue.jobs(True))
            t.write_json(q / "plan.json", dict(jobs=[vars(j) for j in jobs], max_gpu=5))
            result = dict(
                primary=dict(gain=1, loss=0, both=0, neither=31, ONE=0, BI=1, delta_pp=3.125),
                step4=dict(delta_pp=0),
            )
            summary = t.m50_repeat_report.summary({r: result for r in t.full.REPS})
            summary["step4_deltas_pp"] = [0, 0, 0]
            t.write_json(q / "COMPLETE.json", dict(jobs=34, result=summary))
            for job in jobs:
                t.write_json(q / (job.name + ".ok.json"), dict(rc=0, outputs=job.outputs))
                for path in job.outputs:
                    (root / path).parent.mkdir(exist_ok=True, parents=True)
                    t.write_json(root / path, summary if path == "summary.json" else result)
            self.assertTrue(t.parent_done(root))
            (root / "r3/BI/RESTORED.json").unlink()
            with self.assertRaisesRegex(ValueError, "Invalid predecessor"):
                t.parent_done(root)

    def test_dispatch_all_draws_once_after_busy_card(self):
        launched = []
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            g = dict(
                models={label: dict(arm=label.split("-")[-1], policy="p") for label in t.LABELS}
            )
            plan = dict(run="run", reference="ref")

            def start(cmd, **kw):
                label, i = cmd[-3], int(cmd[-2])
                proc = Mock(pid=1)
                if not launched:
                    launched.append("busy")
                    proc.poll.return_value = t.BUSY
                    return proc
                launched.append((label, i))
                ep = t.identity(label, g, plan)
                t.write_json(base / (t.tag(label, i) + ".ok.json"), t.receipt(label, i, ep))
                proc.poll.return_value = 0
                return proc

            def wait(_):
                running = json.loads((base / "status.json").read_text())["running"]
                self.assertLessEqual(len(running), 5)
                self.assertEqual(len({x["card"] for x in running.values()}), len(running))

            with (
                patch.object(t, "OUT", base),
                patch.object(t, "STATE", base),
                patch.object(t.subprocess, "Popen", side_effect=start),
                patch.object(t.time, "sleep", side_effect=wait),
                patch.object(t.queue, "idle", side_effect=lambda used: sorted(set("01234") - used)),
                patch("builtins.print"),
            ):
                t.run_shards(g, plan)
            self.assertEqual(len(launched), 36)
            draws = {(a, j) for a, i in launched[1:] for j in t.indices(i)}
            self.assertEqual(len(draws), 10752)
