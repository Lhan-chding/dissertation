"""Lifecycle, duplicate prevention, and transport regressions for recovery 1771182."""

import importlib.util
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

path = Path(__file__).resolve().parents[1] / "satdose_watch_recovery_1771182.py"
spec = importlib.util.spec_from_file_location("satdose_watch_recovery", path)
watch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch)
X = dict(
    job=777,
    release_sha256="f" * 64,
    incident_sha256="e" * 64,
    authorization_sha256="d" * 64,
    sources={watch.AUDITOR: "c" * 64, watch.LAUNCHER: "b" * 64},
)
COMPLETE = dict(state="COMPLETED", exit="0:0")
ACTIVE = dict(state="RUNNING", exit="0:0")
FAILED = dict(state="FAILED", exit="0:15")


class RecoveryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.base = self.root / "recover"
        self.base.mkdir()
        self.pair = self.root / "wave-06"
        self.transport = self.base / "watch_transport"
        self.transport.mkdir()
        for name, obj in (("BASE", self.base), ("PAIR", self.pair), ("TRANSPORT", self.transport)):
            self.mock(name, new=obj)

    def mock(self, name, **kwargs):
        obj = patch.object(watch, name, **kwargs)
        self.addCleanup(obj.stop)
        return obj.start()

    def cpu_intent(self, stage="endpoint", digest=""):
        d = self.transport / (stage + "-0001")
        name = "LH-R1771182-" + stage + "-0001"
        d.mkdir()
        watch.publish(
            d / "INTENT.json", dict(name=name, binding=X, command=watch.op(stage, X, digest))
        )
        return d, name

    def test_active_job_reports_progress_without_starting_audit(self):
        endpoint = self.base / "run/endpoint"
        endpoint.mkdir(parents=True)
        (endpoint / "one.COMPLETE.json").touch()
        (endpoint / "two.BEGIN.json").touch()
        self.mock("bind")
        self.mock("accounting", return_value=ACTIVE)
        cpu = self.mock("ensure_cpu")
        value = watch.current(X)
        self.assertEqual((value["retained_complete"], value["recovery_complete_files"]), (86, 1))
        cpu.assert_not_called()

    def test_failed_gpu_never_schedules_another_job(self):
        self.mock("bind")
        self.mock("accounting", return_value=FAILED)
        cpu = self.mock("ensure_cpu")
        with self.assertRaisesRegex(ValueError, "Job requires review"):
            watch.current(X)
        cpu.assert_not_called()

    def test_accounting_unavailable_retries_but_wrong_identity_blocks(self):
        query = self.mock("scheduler", return_value=[])
        with self.assertRaises(watch.WaitForObservation):
            watch.accounting(X["job"], watch.RECOVERY_NAME, 2)
        query.return_value = [
            [
                "777",
                "foreign",
                "varun024",
                "rose",
                watch.QOS,
                "cluster02",
                "RUNNING",
                "0:0",
                "gres/gpu=2,gres/gpu:pro6000=2",
            ]
        ]
        with self.assertRaisesRegex(ValueError, "Foreign"):
            watch.accounting(X["job"], watch.RECOVERY_NAME, 2)

    def test_interrupted_submit_recovers_by_exact_name(self):
        _, name = self.cpu_intent()
        self.mock("matching_jobs", return_value={10})
        acct = self.mock("accounting", return_value=dict(job=10, **ACTIVE))
        submit = self.mock("submit_cpu")
        self.assertEqual(watch.ensure_cpu("endpoint", X)["status"], "CPU_ACTIVE")
        acct.assert_called_once_with(10, name, 0)
        submit.assert_not_called()

    def test_uncertain_submission_without_id_cannot_resubmit(self):
        self.cpu_intent()
        self.mock("matching_jobs", return_value=set())
        submit = self.mock("submit_cpu")
        with self.assertRaises(watch.WaitForObservation):
            watch.ensure_cpu("endpoint", X)
        submit.assert_not_called()

    def test_known_qos_rejection_allows_fresh_cpu_attempt(self):
        d, _ = self.cpu_intent()
        watch.publish(
            d / "SUBMIT.json",
            dict(returncode=1, stderr="Batch job submission failed: QOSMaxSubmitJobPerUserLimit"),
        )
        self.mock("matching_jobs", return_value=set())
        submit = self.mock("submit_cpu", return_value={"status": "CPU_SUBMITTED"})
        self.assertEqual(watch.ensure_cpu("endpoint", X)["status"], "CPU_SUBMITTED")
        self.assertEqual(submit.call_args.args[0], self.transport / "endpoint-0002")

    def test_timeout_leaves_intent_for_reconciliation(self):
        name = "LH-R1771182-endpoint-0001"
        d = self.transport / "endpoint-0001"
        with (
            patch.object(
                watch.subprocess, "run", side_effect=subprocess.TimeoutExpired("sbatch", 90)
            ),
            self.assertRaises(watch.WaitForObservation),
        ):
            watch.submit_cpu(d, "endpoint", name, X, "")
        self.assertEqual(watch.read(d / "INTENT.json")["name"], name)
        self.assertFalse((d / "SUBMIT.json").exists())

    def test_capacity_deferral_must_prove_no_submission(self):
        d, _ = self.cpu_intent("launch", "a" * 64)
        row = dict(job=555, state="FAILED", exit="3:0")
        output = d / "stdout-555.log"
        for mutations, expected in ((0, True), (1, False), (None, False)):
            with self.subTest(mutations=mutations):
                output.write_text(
                    json.dumps(
                        {
                            "deferred": dict(
                                status="CAPACITY_DEFERRED", wave=6, submission_mutations=mutations
                            )
                        }
                    )
                )
                self.assertEqual(watch.safe_capacity_deferral("launch", row, d), expected)
        self.pair.mkdir()
        self.assertFalse(watch.safe_capacity_deferral("launch", row, d))

    def test_read_only_accounting_fault_can_retry_but_bad_evidence_cannot(self):
        d, _ = self.cpu_intent("final")
        row = dict(job=222, state="FAILED", exit="1:0")
        e = d / "stderr-222.log"
        e.write_text(
            "subprocess.CalledProcessError: Command '['sacct', '-j', '123']' "
            "returned non-zero exit status 1.\n"
        )
        self.assertTrue(watch.transient_cpu_error("final", row, d))
        e.write_text("ValueError: Missing/extra MAIN endpoint\n")
        self.assertFalse(watch.transient_cpu_error("final", row, d))

    def final_setup(self, left, right):
        self.pair.mkdir()
        (self.pair / "RELEASE_RESULT.json").touch()
        (self.base / "INDEPENDENT_AUDIT.json").write_text("{}")
        self.mock("bind")
        self.mock("verified_output")
        self.mock("accounting", side_effect=[COMPLETE, left, right])
        self.mock("inspect_pair", return_value={"11031": 301, "11032": 302})
        return self.mock(
            "ensure_cpu",
            side_effect=[{"status": "CPU_COMPLETE"}, {"status": "CPU_SUBMITTED", "phase": "final"}],
        )

    def test_one_busy_final_lane_keeps_watching(self):
        cpu = self.final_setup(COMPLETE, ACTIVE)
        self.assertEqual(watch.current(X)["status"], "FINAL_PAIR_ACTIVE")
        cpu.assert_called_once_with("endpoint", X)

    def test_one_failed_and_one_running_lane_blocks(self):
        cpu = self.final_setup(ACTIVE, FAILED)
        with self.assertRaisesRegex(ValueError, "Job requires review"):
            watch.current(X)
        cpu.assert_called_once_with("endpoint", X)

    def test_two_completed_lanes_trigger_final_audit(self):
        cpu = self.final_setup(COMPLETE, COMPLETE)
        self.assertEqual(watch.current(X)["phase"], "final")
        self.assertEqual(cpu.call_args.args, ("final", X))

    def test_invalid_transfer_cannot_mark_experiment_finished(self):
        value = dict(receipt_sha256="e" * 64, bundle=dict(sha256="f" * 64))
        result = subprocess.CompletedProcess([], 0)
        with (
            patch.object(watch.subprocess, "run", return_value=result),
            self.assertRaises(watch.WaitForObservation),
        ):
            watch.download(self.root, X, value)
        self.assertFalse((self.root / "final").exists())


if __name__ == "__main__":
    unittest.main()
