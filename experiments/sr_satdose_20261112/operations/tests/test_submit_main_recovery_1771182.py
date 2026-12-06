import unittest
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

spec = spec_from_file_location(
    "single_recovery_submit",
    Path(__file__).resolve().parents[1] / "satdose_submit_main_recovery_1771182.py",
)
operator = module_from_spec(spec)
spec.loader.exec_module(operator)


class SingleLaneSubmissionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        binding = patch.object(operator, "BASE", self.base)
        binding.start()
        self.addCleanup(binding.stop)
        self.m = Mock()
        self.ref = {"path": "admission", "sha256": "f" * 64}
        self.m.ref.return_value = self.ref
        self.m.QOS = "soujanya-poria-startfund-2026-03"

    def test_interrupted_response_never_submits_another_job(self):
        self.m.observed.return_value = ""
        (self.base / "SUBMIT_INTENT.json").write_text("{}")
        self.m.read.return_value = dict(admission=self.ref, argv=[], launcher=self.ref)
        with self.assertRaisesRegex(ValueError, "Interrupted intent differs"):
            operator.submit(self.m, self.ref)
        self.m.run.assert_not_called()

    def test_existing_job_without_intent_is_not_duplicated(self):
        self.m.observed.return_value = "555|" + operator.JOB_NAME + "\n"
        with self.assertRaisesRegex(ValueError, "already exists"):
            operator.submit(self.m, self.ref)
        self.m.run.assert_not_called()

    def test_no_gpu_room_leaves_submission_slot_unused(self):
        self.m.observed.return_value = ""
        self.m.capacity.return_value = dict(free_slots=2, gpu_headroom=1)
        self.assertEqual(operator.submit(self.m, self.ref)["status"], "WAIT_FOR_CAPACITY")
        self.assertFalse((self.base / "SUBMIT_INTENT.json").exists())
        self.m.run.assert_not_called()

    def test_successful_release_is_idempotent(self):
        for name in ("RELEASE_RESPONSE.json", "RELEASE.json"):
            (self.base / name).write_text("{}")
        self.m.read.side_effect = [dict(admission=self.ref, job_id=71), dict(returncode=0)]
        self.assertEqual(operator.submit(self.m, self.ref), dict(status="RELEASED", job_id=71))
        self.m.run.assert_not_called()

    def test_unknown_draw_requires_specific_decision(self):
        self.m.ref.side_effect = [
            {"sha256": operator.ORIGINAL_SHA},
            {"sha256": operator.INCIDENT_SHA},
        ]
        self.m.read.side_effect = [
            {"interrupted_request_id": "draw/87"},
            dict(failed_job=1771182, request_id="draw/88", retry_interrupted_request=True),
        ]
        with self.assertRaisesRegex(ValueError, "replay decision missing"):
            operator.admission(self.m)


if __name__ == "__main__":
    unittest.main()
