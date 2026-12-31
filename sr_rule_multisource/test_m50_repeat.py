import copy
from pathlib import Path
from unittest import TestCase, skipUnless

from . import m50_fork, m50_panel, m50_repeat, m50_repeat_report, step4


class RepeatTests(TestCase):
    def test_disjoint_group_seeds_change_only_training_rng(self):
        rows = [
            dict(key=f"gain{k}", group_seed=str(k), prompt="same", policy_keep=dict(ONE=1, BI=0))
            for k in range(64)
        ]
        dev = [dict(seeds=["617"])]
        before = copy.deepcopy([rows, dev])
        schedules = m50_repeat.schedules(rows, dev)
        self.assertEqual([rows, dev], before)
        self.assertEqual(schedules, m50_repeat.schedules(rows, dev))
        seen = set(range(64)) | {617}
        for rep in (1, 2, 3):
            for orig, r in zip(rows, schedules[rep], strict=True):
                self.assertEqual(orig, dict(r, group_seed=orig["group_seed"]))
                seed = m50_panel.pilot.seed_for(r) & 0xFFFFFFFF
                self.assertNotIn(seed, seen)
                seen.add(seed)
        self.assertEqual(len(seen), 257)
        with self.assertRaises(ValueError):
            m50_repeat.schedules([rows[0], rows[0]], dev)

    def test_summary_excludes_original_and_keeps_losses(self):
        def value(gain, loss):
            return dict(
                primary=dict(
                    gain=gain,
                    loss=loss,
                    both=1,
                    neither=31 - gain - loss,
                    BI=gain + 1,
                    ONE=loss + 1,
                    delta_pp=100 * (gain - loss) / 32,
                )
            )

        results = {1: value(8, 0), 2: value(0, 2), 3: value(2, 2)}
        metrics = m50_repeat_report.summary(results)
        self.assertEqual(metrics["deltas_pp"], [25, -6.25, 0])
        self.assertEqual(
            (metrics["mean_pp"], metrics["positive"], metrics["at_least_25"]), (6.25, 1, 1)
        )
        for run in results.values():
            run["counts"] = {arm: {"both": {"J_eval": 1}} for arm in m50_repeat.ARMS}
        text = m50_repeat_report.render(results, metrics)
        self.assertIn("|r2|3|1|0|2|-6.250|1|1|", text)
        self.assertIn("1/3 为正向", text)
        for bad in ({1: results[1]}, {**results, 0: results[1]}):
            with self.assertRaises(ValueError):
                m50_repeat_report.summary(bad)
        results[1]["primary"]["both"] = 0
        with self.assertRaises(ValueError):
            m50_repeat_report.summary(results)

    def test_scope_isolates_and_restores_after_failure(self):
        def paths():
            return (m50_panel.OUT, m50_panel.INITIAL, m50_panel.RUN, m50_fork.OUT, step4.KIT)

        old = paths()
        dest = Path("other")
        with self.assertRaises(RuntimeError), m50_repeat.scope(dest, {"run": "new"}):
            self.assertEqual(paths()[:4], (dest, dest / "shared", "new", dest))
            step4.KIT = dest
            raise RuntimeError("test")
        self.assertEqual(paths(), old)

    @skipUnless((m50_repeat.OUT / "plan.json").exists(), "requires frozen schedules")
    def test_registered_panels(self):
        orig = m50_repeat.BASE
        train, dev = [m50_panel.read_rows(orig / f"{k}.jsonl") for k in ("train", "dev")]
        cfg = m50_panel.load_json(orig / "registration.json")
        runs = m50_repeat.prepare(cfg, train, dev, False)
        for dest, c, rows in runs.values():
            with m50_repeat.scope(dest, c):
                m50_panel.validate(rows, dev)
        with self.assertRaises(ValueError):
            m50_repeat.prepare(cfg, train, dev[::-1], False)
