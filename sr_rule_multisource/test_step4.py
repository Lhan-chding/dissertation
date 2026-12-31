"""Run CPU-only with the frozen kit and staging directory, no model allocation."""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from . import step4


class SafetyTests(unittest.TestCase):
    def test_later_steps_keep_actual_step_in_both_masks(self):
        for step in range(1, 5):
            row = dict(step=step, slot=0, group_seed="3", policy_keep={"ONE": 0, "BI": 1})
            scores = [dict(J_train=int(i < 2), target=int(i < 2)) for i in range(8)]
            masked = list(step4.pilot.masked(row, scores))
            self.assertEqual({(s["arm"], s["step"]) for s in masked}, {("ONE", step), ("BI", step)})

    def test_shared_start_rejects_changed_or_missing_group(self):
        groups = [dict(slot=i, variant="D3", root_id=i, authority="C") for i in range(16)]
        reg = dict(
            pilot={"local_start": "identity"}, policies={"START": "p"}, reference="r", code="c"
        )
        digests = [f"{i:064x}" for i in range(16)]

        def read(folder, arm, slot, row, identity):
            self.assertEqual((folder, arm, slot), (step4.INITIAL, "START", row["slot"]))
            return [{}] * 8, {"sha256": digests[slot]}

        with (
            patch.object(step4.pilot, "trajectory", side_effect=read),
            patch.object(step4, "validate_batch"),
            patch.object(step4, "score_batch", return_value=[{}] * 8),
        ):
            _, reg["initial_raw"] = step4.local_batch(groups, {}, reg, "ONE")
            for arm in step4.ARMS:
                self.assertEqual(len(step4.first_batch(groups, {}, reg, arm)), 16)
            with self.assertRaisesRegex(ValueError, "Incomplete START"):
                step4.first_batch(groups[:-1], {}, reg, "ONE")
            digests[3] = "a" * 64
            with self.assertRaisesRegex(ValueError, "Different shared START"):
                step4.first_batch(groups, {}, reg, "BI")

    def test_pair_requires_peer_access_and_distinct_a100s(self):
        cuda = Mock()
        cuda.is_available.return_value = True
        cuda.device_count.return_value = 2
        cuda.current_device.return_value = 0
        cuda.get_device_name.return_value = "NVIDIA A100-SXM4-80GB"
        props = [
            SimpleNamespace(major=8, minor=0, total_memory=80 * 1024**3, uuid=i) for i in (0, 1)
        ]
        cuda.get_device_properties.side_effect = props.__getitem__
        cuda.can_device_access_peer.return_value = True
        self.assertFalse(step4.check_pair(cuda)["cpu_offload"])
        cuda.can_device_access_peer.return_value = False
        with self.assertRaises(ValueError):
            step4.check_pair(cuda)
        cuda.can_device_access_peer.return_value = True
        props[0].uuid = 1
        with self.assertRaises(ValueError):
            step4.check_pair(cuda)
        props[0].uuid = 0
        cuda.device_count.return_value = 1
        with self.assertRaises(ValueError):
            step4.check_pair(cuda)

    def test_wrong_arm_and_skipped_commit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for step in (2, 1):
                d = root / f"step-{step:03d}"
                d.mkdir()
                step4.write_json(d / "COMMIT.json", dict(identity={"arm": "BI"}, step=step))
                with self.assertRaisesRegex(ValueError, "Broken step chain"):
                    step4.chain(root, {"arm": "ONE"})

    @unittest.skipUnless(importlib.util.find_spec("bridge"), "needs kit")
    def test_schedule(self):
        import bridge

        kit = Path(bridge.__file__).parent
        plan = step4.plan(kit)
        self.assertEqual(list(plan), [1, 2, 3, 4])
        with patch.object(
            step4, "read_rows", return_value=[r for rows in plan.values() for r in rows]
        ):
            plan[2][0]["kl_keep"] = 0
            with self.assertRaisesRegex(ValueError, "Missing KL"):
                step4.plan(kit)

    @unittest.skipUnless((step4.PILOT / "g8_shadow.jsonl").is_file(), "needs frozen trajectories")
    def test_all_first_batch_replayed_and_negative_checks(self):
        import sys

        identity = step4.load_json(step4.PILOT / "identity.json")
        legacy = step4.BUNDLE_PATH / "reference/cluster_sources/locked_dependencies/legacy_files"
        reg = dict(
            policies=identity["policies"],
            code=step4.sha(step4.__file__),
            reference=step4.read_rows(step4.PILOT / "g8_shadow.jsonl")[0]["reference_sha256"],
        )
        group = step4.plan(step4.KIT)[1]
        by_arm = {}
        with patch.object(sys, "path", [str(legacy), *sys.path]):
            for arm in step4.ARMS:
                batches = step4.first_batch(group, identity, reg, arm)
                raw, scores = step4.flat_batch(batches, group, arm)
                self.assertEqual(len(raw), 128)
                self.assertEqual(len({s["request_id"] for s in scores}), 128)
                self.assertEqual(sum(s["policy_keep"] for s in scores), 72)
                by_arm[arm] = [s["trajectory_sha256"] for s in scores]
                with self.assertRaisesRegex(ValueError, "sampling identity"):
                    step4.validate_batch(group[0], raw[:8], "wrong", reg["reference"])
                batches[0][1][0]["adv_used"] = 12
                with self.assertRaisesRegex(ValueError, "normalization"):
                    step4.flat_batch(batches, group, arm)
        self.assertEqual(by_arm["ONE"], by_arm["BI"])
