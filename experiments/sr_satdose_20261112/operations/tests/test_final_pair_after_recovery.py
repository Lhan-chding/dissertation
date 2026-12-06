"""CPU regression checks for resuming the final wave after original job 1771182."""

import importlib.util
import json
import os
import unittest
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

OPS = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


mod = load("final_pair_test", OPS / "satdose_final_pair_after_recovery.py")
release = {"path": "release", "sha256": "1" * 64}
audit = {"path": "audit", "sha256": "2" * 64}


class FinalPairTests(unittest.TestCase):
    def test_audit_requires_entire_population_and_preserved_attempt(self):
        value = dict(
            schema="sr-satdose-main-recovery-audit-v1",
            status="MAIN_RECOVERY_ENDPOINT_INDEPENDENTLY_VERIFIED",
            key=mod.FAILED,
            release=release,
            original_job_id=1771182,
            recovery_job_id=1772001,
            original_completed=86,
            new_completed=170,
            assigned=256,
            responses=256,
            unknown=0,
            interrupted_original_attempts=1,
            rows_sha256="b" * 64,
            records={"sha256": "b" * 64},
        )
        mod.audit_identity(value, release)
        for key, wrong in (
            ("key", mod.PEER),
            ("unknown", 1),
            ("original_job_id", 1771181),
            ("recovery_job_id", 1771182),
            ("interrupted_original_attempts", 0),
            ("original_completed", 85),
            ("new_completed", 169),
            ("responses", 255),
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                mod.audit_identity(dict(value, **{key: wrong}), release)

    def test_original_cancelled_accounting_is_required(self):
        qos = "teacher"
        text = (
            f"1771182|LH-SATDOSE-MAIN-11032-T1-s16|FAILED|0:15|rose|{qos}|cluster02\n"
            "1771182.batch|batch|CANCELLED|0:15|||\n1771182.extern|extern|COMPLETED|0:0|||\n"
            "1771182.0|python|CANCELLED by 295800338|0:15|||"
        )
        mod.require_failed_allocation(text, qos)
        for bad in (
            text.replace("FAILED", "COMPLETED"),
            text.replace("1771182.0", "1771181.0"),
            text.replace("0:15", "0:0"),
            text.replace(qos, "normal"),
        ):
            with self.assertRaises(ValueError):
                mod.require_failed_allocation(bad, qos)

    def test_commands_send_only_two_registered_final_endpoints(self):
        original = load("frozen_launcher_test", OPS / "satdose_launch_parallel_main.py")
        pins = {"parallel_sources": {mod.AUDITOR: "c" * 64}}
        with patch.object(mod, "read", return_value=pins), patch.object(original, "load"):
            mod.configure_submitter(original, "d" * 64, {"independent_audit": audit})
        for seed in mod.SEEDS:
            command = original.intended_command(seed, 6, release)
            self.assertIn("--gpus=pro6000:2", command)
            self.assertIn("--qos=soujanya-poria-startfund-2026-03", command)
            self.assertIn(f"--job-name=LH-SATDOSE-MAIN-{seed}-T1-s24", command)
            self.assertEqual(
                command[-8:],
                [
                    str(mod.SHELL),
                    str(mod.RELEASE),
                    release["sha256"],
                    str(seed),
                    "T1",
                    "24",
                    "6",
                    "d" * 64,
                ],
            )
        for seed, wave in ((11031, 5), (11032, 5), (12345, 6)):
            with self.assertRaises(ValueError):
                original.intended_command(seed, wave, release)

    def test_pair_capacity_with_array_elements(self):
        original = load("pair_capacity_test", OPS / "satdose_launch_parallel_main.py")
        pins = {"parallel_sources": {mod.AUDITOR: "c" * 64}}
        ordinary = Mock(side_effect=ValueError("Unresolved or duplicate queue job"))
        reader = Mock()
        original.measure_capacity = ordinary
        with (
            patch.object(mod, "read", return_value=pins),
            patch.object(original, "load", return_value=reader) as dependencies,
        ):
            mod.configure_submitter(original, "d" * 64, {"independent_audit": audit})
            for slots, gpu, status in (
                (1, 5, "CAPACITY_DEFERRED"),
                (3, 3, "CAPACITY_DEFERRED"),
                (2, 4, "CAPACITY_READY"),
            ):
                reader.array_aware_capacity.return_value = dict(free_slots=slots, gpu_headroom=gpu)
                self.assertEqual(original.capacity()["status"], status)
            dependencies.assert_called_with(
                mod.ARRAY_READER, mod.ARRAY_READER_SHA, "final_array_capacity"
            )
            reader.array_aware_capacity.side_effect = ValueError("Queue changed during observation")
            self.assertEqual(original.capacity()["reason"], "CAPACITY_UNOBSERVED")
            reader.array_aware_capacity.reset_mock()
            ordinary.side_effect = ValueError("QoS unavailable")
            self.assertEqual(original.capacity()["detail"], "QoS unavailable")
            ordinary.side_effect = None
            ordinary.return_value = {"status": "CAPACITY_READY"}
            self.assertEqual(original.capacity(), ordinary.return_value)
            reader.array_aware_capacity.assert_not_called()

    def test_scheduler_inspects_reuses_or_blocks_without_submission(self):
        with TemporaryDirectory() as tmp, ExitStack() as stack:
            root = Path(tmp).resolve()
            pair_dir = root / "wave-06"
            pair_dir.mkdir()
            original_pair = {"sha256": mod.ORIGINAL_PAIR_SHA}
            b = dict(independent_audit=audit, original_wave_pair=original_pair)
            (pair_dir / "PAIR.json").write_text(
                json.dumps({"previous_results": {mod.FAILED: audit}})
            )
            bind = root / "binding"
            bind.write_text(json.dumps(b))
            stack.enter_context(patch.multiple(mod, BINDING=bind, BATCH=root))
            stack.enter_context(patch.dict(os.environ, CUDA_VISIBLE_DEVICES=""))
            submitter = Mock()
            stack.enter_context(patch.object(mod, "import_source", return_value=submitter))
            stack.enter_context(patch.object(mod, "binding_value", return_value=b))
            stack.enter_context(patch.object(mod, "configure_submitter"))
            confirmed = {
                "status": "WAVE_RELEASE_CONFIRMED",
                "result": {"jobs": {"11031": 1, "11032": 2}},
            }
            submitter.inspect_wave.return_value = confirmed
            args = SimpleNamespace(inspect=True, audit_sha256=audit["sha256"])
            self.assertEqual(mod.scheduler(args), confirmed)
            args.inspect = False
            self.assertEqual(mod.scheduler(args), {"result": confirmed["result"]})
            submitter.inspect_wave.return_value = {"status": "WAVE_INCOMPLETE_UNKNOWN_NO_RETRY"}
            with self.assertRaises(ValueError):
                mod.scheduler(args)
            submitter.remote_launch.assert_not_called()

    def test_native_merge_preserves_prefix_and_all_170_suffix_ids(self):
        ids = [f"row-{i}" for i in range(256)]
        refs = [{"path": rid + ".COMPLETE.json", "sha256": rid} for rid in ids]
        result = dict(
            job_id=1772001,
            original_job_id=1771182,
            release=release,
            terminal="terminal",
            status="MAIN_ENDPOINT_RECOVERY_COMPLETE",
            close="close",
            endpoint_binding="bind",
            receipt="receipt",
            process_identity="recovery process",
        )
        rows = [
            dict(
                request_id=rid,
                job_id=1771182 if i < 86 else 1772001,
                complete_sha256=rid,
                native_capture_sha256=rid,
            )
            for i, rid in enumerate(ids)
        ]
        orphan = "interrupted first BEGIN"
        receipt = dict(
            complete_files=refs,
            interrupted_begin=orphan,
            raw_parts=["raw1", "raw2"],
            accounting_parts=["accounting1", "accounting2"],
        )
        report = dict(
            recovery_job_id=1772001,
            release=release,
            terminal="terminal",
            records="rows",
            retained_interrupted_begin=orphan,
            recovery_result="result",
        )
        observed = Mock()
        observed.json.side_effect = {"result": result, "rows": rows, "receipt": receipt}.__getitem__
        observed.ref.side_effect = lambda r: Path(r["path"] if isinstance(r, dict) else r)

        def native(path):
            rid = path.name.split(".")[0]
            return dict(
                request_id=rid, native_capture_path=rid + ".CAPTURE.json", native_capture_sha256=rid
            )

        self.assertEqual(
            mod.recovered_process(SimpleNamespace(read=native), observed, report, ids),
            "recovery process",
        )
        rows[86]["job_id"] = 1771182
        with self.assertRaisesRegex(ValueError, "Recovery row changed"):
            mod.recovered_process(SimpleNamespace(read=native), observed, report, ids)

    def test_installed_launcher_matches_pinned_script(self):
        self.assertEqual(mod.sha(OPS.parent / "scheduling" / mod.SHELL.name), mod.SHELL_SHA)
        self.assertEqual(mod.sha(OPS / mod.ARRAY_READER.name), mod.ARRAY_READER_SHA)


if __name__ == "__main__":
    unittest.main()
