import io
from contextlib import nullcontext, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from . import m50_full as full
from . import m50_full_panel as panel
from . import m50_full_report as report


class FullTests(TestCase):
    def test_continue_from_four_through_24(self):
        src = Path("r1/BI")
        prior = dict(step=4, policy_sha256="s4")
        ident = dict(parent_commit="s4", run_id="fork", run="rep", reference="ref")
        engine = Mock()
        engine.backend.storage.gpu_peak_stats.return_value = {}
        restored = []

        def restore(engine, root, marker):
            engine.step = marker["step"]
            engine.backend.policy_sha256 = marker["policy_sha256"]
            restored.append((root, engine.step))

        def capture(engine, arm, block, cache, ep, training):
            self.assertEqual(ep["previous"], f"s{engine.step}")
            return [(None, None, dict(file="receipt"))] * 16

        def update(engine, batches, block, arm):
            self.assertEqual(arm, "BI")
            self.assertEqual(block[0]["step"], engine.step + 1)
            engine.step += 1
            return (
                [],
                [],
                [],
                dict(
                    policy_after_sha256=f"s{engine.step}",
                    policy_before_sha256=f"s{engine.step - 1}",
                ),
            )

        def commit(stage, dest, engine, identity, previous, artifacts):
            self.assertEqual(previous, f"s{engine.step - 1}")
            self.assertEqual(dest.name, f"step-{engine.step:03d}")
            engine.backend.policy_sha256 = f"s{engine.step}"
            return dict(step=engine.step, policy_sha256=engine.backend.policy_sha256)

        rows = [dict(step=i) for i in range(1, 25) for _ in range(16)]
        with (
            TemporaryDirectory() as d,
            patch.object(full.step4, "a100_pair", return_value=nullcontext([])),
            patch.object(full, "Engine", return_value=engine),
            patch.object(full.step4, "restore", side_effect=restore),
            patch.object(full.step4, "capture", side_effect=capture),
            patch.object(full.panel, "validate_raw"),
            patch.object(full.step4, "advance", side_effect=update),
            patch.object(full, "sha", side_effect=lambda p: f"s{engine.step}"),
            patch.object(full, "publish", side_effect=commit),
            redirect_stdout(io.StringIO()),
        ):
            root = Path(d)
            full.train([None, None], rows, root, "BI", src, prior, ident)
            self.assertEqual(restored, [(src, 4), (root, 24)])
            self.assertEqual(
                full.load_json(root / "RESTORED.json"), dict(commit="s24", policy="s24")
            )

    def test_broken_link(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            (root / "step-006").mkdir()
            ident = dict(parent_commit="four")
            full.write_json(root / "step-006/COMMIT.json", dict(identity=ident, step=6))
            with self.assertRaisesRegex(ValueError, "Broken continuation"):
                full.chain(root, ident, dict(step=4))

    @skipUnless((panel.OUT / "plan.json").exists(), "needs frozen server inputs")
    def test_fixed_panel(self):
        dev = panel.read_rows(panel.OUT / "dev.jsonl")
        seeds = set()
        for i in panel.REPS:
            rows = panel.read_rows(panel.OUT / f"r{i}/train.jsonl")
            self.assertEqual(rows[:64], panel.read_rows(panel.repeats.OUT / f"r{i}/train.jsonl"))
            panel.validate(rows, dev)
            seeds.update(int(r["group_seed"]) & 0xFFFFFFFF for r in rows)
        self.assertEqual(len(seeds), 3 * 384)
        with self.assertRaises(ValueError):
            panel.validate(rows[:-16] + rows[:16], dev)

    @skipUnless((panel.repeats.BASE / "results.json").exists(), "needs original DEV")
    def test_replay_and_wrong_seed(self):
        root = panel.repeats.BASE
        dev = panel.read_rows(root / "dev.jsonl")
        draws = panel.read_rows(root / "scores.jsonl")
        by_arm = {a: [s for s in draws if s["arm"] == a] for a in report.report.ARMS}
        metrics = report.matched(by_arm, dev)
        old = full.load_json(root / "results.json")
        for k, v in metrics.items():
            self.assertEqual(v, old[k])
        by_arm["ONE"][0]["seed"] = "different"
        with self.assertRaisesRegex(ValueError, "Changed input or seed"):
            report.matched(by_arm, dev)
