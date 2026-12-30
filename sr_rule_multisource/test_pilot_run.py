"""CPU checks for the pilot budget, public interface and immutable native batches."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import pilot_run as run


class TestSignals(unittest.TestCase):
    def test_group_mask_after_normalization(self):
        row = dict(group_seed="12", slot=3, policy_keep={"ONE": 0, "BI": 1})
        for successes in (0, 1, 4, 8):
            scores = [dict(J_train=int(i < successes), target=int(i < successes)) for i in range(8)]
            values = list(run.masked(row, scores))
            self.assertEqual(len(values), 16)
            self.assertEqual({s["F"] for s in values}, {successes * (8 - successes)})
            self.assertEqual({s["adv_used"] for s in values[:8]}, {0})
            self.assertAlmostEqual(sum(s["adv_used"] for s in values[8:]), 0)
            self.assertAlmostEqual(
                sum(s["adv_used"] ** 2 for s in values[8:]), 8 if 0 < successes < 8 else 0
            )
        with self.assertRaises(ValueError):
            list(run.masked(row, scores[:-1]))

    def test_rng(self):
        self.assertEqual(run.seed_for({"group_seed": str(2**63 - 1)}), 2**63 - 1)
        for invalid in (1.0, 123, "4.2", str(2**63)):
            with self.assertRaises(ValueError):
                run.seed_for({"seeds": [invalid]})

    def test_cache_identity_and_uncertain_attempt(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            row = dict(key="a", group_seed="4816")
            ident = dict(policies={"START": "abc"})
            params = (out, "START", 0, row, ident)
            with patch.object(
                run, "generate", return_value=[{"policy_sha256": "abc"}] * 8
            ) as sampler:
                original = run.trajectory(*params, engine=object())
                self.assertEqual(original, run.trajectory(*params))
                sampler.assert_called_once()
                self.assertEqual(sampler.call_args.args[-2:], (4816, 8))
                with self.assertRaises(ValueError):
                    run.trajectory(out, "START", 0, dict(row, key="other"), ident)
                (out / "raw/START/000/complete.json").unlink()
                with self.assertRaises(FileExistsError):
                    run.trajectory(*params, engine=object())
                sampler.assert_called_once()

    @unittest.skipUnless(importlib.util.find_spec("bridge"), "requires frozen kit")
    def test_frozen_inputs_and_budget(self):
        import bridge

        kit = Path(bridge.__file__).resolve().parent
        run.verify_kit(kit)
        jobs = run.schedule(kit)
        self.assertEqual({arm: len(rows) for arm, rows in jobs.items()}, {"START": 112, "M50": 160})
        self.assertEqual(
            sum(8 if "group_seed" in r else 1 for rows in jobs.values() for r in rows), 384
        )
        for rows in jobs.values():
            for row in rows:
                p = run.public_input(kit, row)
                self.assertEqual(
                    set(p), {"image_file", "root", "prompt", "assistant_prefill", "image_sha256"}
                )
                self.assertNotIn(row["key"], p["prompt"])
                self.assertNotIn(p["image_file"], p["prompt"])
                self.assertEqual(p["assistant_prefill"], "{")
                self.assertEqual(
                    run.seed_for(row), int(row["group_seed"] if "slot" in row else row["seeds"][0])
                )
