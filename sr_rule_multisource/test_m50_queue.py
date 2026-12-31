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
    def test_busy_and_reserved_cards(self):
        cards = [[str(i), "NVIDIA A100-SXM4-80GB", "0", f"uuid{i}"] for i in range(8)]
        cards[1][2] = "128"
        with (
            patch.object(q, "query", side_effect=[cards, [["uuid0", str(os.getpid())]]]),
            patch.object(Path, "stat", return_value=Mock(st_uid=os.getuid())),
        ):
            self.assertEqual(q.idle({"2", "3"}), ["4", "5"])

    def simulate(self, failure=None):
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
                patch.object(q, "start", side_effect=start),
                patch.object(q, "idle", side_effect=lambda used: sorted(set("01234") - used)),
                patch.object(q.time, "sleep", side_effect=wait),
                redirect_stdout(io.StringIO()),
            ):
                if failure:
                    with self.assertRaisesRegex(RuntimeError, "Incomplete DAG"):
                        q.supervise()
                    self.assertTrue((state / f"{failure}.failed.json").exists())
                    self.assertFalse((state / "COMPLETE.json").exists())
                else:
                    q.supervise()
                    self.assertEqual(json.loads((state / "COMPLETE.json").read_text())["jobs"], 35)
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
