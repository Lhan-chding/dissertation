"""CPU regressions for joining one interrupted allocation across two Slurm jobs."""

import copy
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


r = load("recovery_audit", HERE.parent / "satdose_audit_main_recovery_1771182.py")
legacy_tests = load("existing_merge_fixture", HERE / "test_audit_parallel_main.py")
a = r.legacy()
SHA = "a" * 64
NEW = 1779999
ARGS = SimpleNamespace(
    incident_sha256=SHA, authorization_sha256=SHA, release_sha256=SHA, recovery_job_id=NEW
)


def ref(name):
    return {"path": str((r.RECOVERY / name).relative_to(r.ROOT)), "sha256": SHA}


def scheduler_rows(job, name, failed=False):
    rows = legacy_tests.scheduler(job, 11032, "T1", 16)
    rows[0][3] = name
    if failed:
        for row in rows:
            suffix = row[0].partition(".")[2]
            if suffix != "extern":
                row[1:3] = ["CANCELLED by 123" if suffix else "FAILED", "0:15"]
    return rows


def bundle():
    b = legacy_tests.bundle()
    b["status"] = r.FINAL_STATUS
    ep = b["endpoints"][r.KEY]
    items = [row for row in b["rows"] if row["job_id"] == ep["job_id"]]
    old = ep["job_id"]
    b["scheduler"].pop(str(old))
    name = "LH-SATDOSE-MAIN-11032-T1-s16"
    original = {"rows": scheduler_rows(r.OLD_JOB, name, True)}
    updated = {"rows": scheduler_rows(NEW, r.RECOVERY_JOB_NAME)}
    b["scheduler"].update({str(r.OLD_JOB): original, str(NEW): updated})
    b["waves"][5]["jobs"]["11032"] = r.OLD_JOB
    for i, row in enumerate(items):
        row["job_id"] = r.OLD_JOB if i < 86 else NEW
    record_sha = a.digest(a.canonical(items) + b"\n")
    cert = dict(
        schema="sr-satdose-main-recovery-audit-v1",
        status=r.ENDPOINT_STATUS,
        key=r.KEY,
        release=b["release"],
        terminal=b["terminal"],
        auditor_sha256=SHA,
        incident=ref("INCIDENT.json"),
        authorization=ref("AUTHORIZATION.json"),
        original_job_id=r.OLD_JOB,
        recovery_job_id=NEW,
        original_completed=86,
        new_completed=170,
        interrupted_original_attempts=1,
        responses=256,
        unknown=0,
        original_accounting=original,
        recovery_accounting=updated,
        independent_summary=ep["independent_summary"],
        records={**ref("RECOVERED_ROWS.json"), "sha256": record_sha},
        rows_sha256=record_sha,
        ordered_request_ids_sha256=ep["independent_summary"]["evidence"]["request_ids_sha256"],
        recovery_result=ref("run/RESULT.json"),
    )
    audit = {**ref("INDEPENDENT_AUDIT.json"), "sha256": a.digest(a.canonical(cert) + b"\n")}
    ep.update(
        job_id=r.OLD_JOB,
        recovery_job_id=NEW,
        independent_audit=audit,
        result=cert["recovery_result"],
    )
    b.update(recovery=cert, independent_audit=audit)
    return b


class RecoveryAuditTests(unittest.TestCase):
    def setUp(self):
        self.b = bundle()
        ids = [row["request_id"] for row in self.b["rows"]]
        self.enterContext(patch.object(a, "FROZEN_IDS_SHA", a.digest(a.canonical(ids))))

    def test_merge_and_local_bundle_receipt(self):
        r.validate_final(a, self.b, ARGS, SHA)
        result = r.final_receipt(a, self.b, b"serialized", b"compressed")
        self.assertEqual(
            (result["responses"], result["jobs"], result["endpoints"]), (13760, 15, 14)
        )

    def test_a_repeated_capture_cannot_replace_the_interrupted_request(self):
        target = self.b["rows"]
        idx = next(i for i, row in enumerate(target) if row["job_id"] == NEW)
        target[idx] = copy.deepcopy(target[idx - 1])
        with self.assertRaisesRegex(ValueError, "manifest allocation"):
            r.validate_final(a, self.b, ARGS, SHA)

    def test_original_captures_cannot_be_relabelled_or_lost(self):
        row = next(row for row in self.b["rows"] if row["job_id"] == r.OLD_JOB)
        row["job_id"] = NEW
        with self.assertRaisesRegex(ValueError, "wrong physical job"):
            r.validate_final(a, self.b, ARGS, SHA)

    def test_interrupted_attempt_remains_in_costs(self):
        src = [dict(seed=1), dict(seed=2)]
        events = [
            dict(kind="completion_attempts", count=1, metadata={"group_seed": 1}),
            dict(kind="generated_tokens", count=2, metadata={"group_seed": 1}),
            dict(kind="completion_attempts", count=1, metadata={"group_seed": 2}),
        ]
        r.read_events(events, [dict(tokens=[1, 2])], src[:1], src[1])
        with self.assertRaisesRegex(ValueError, "counts differ"):
            r.read_events(events[:-1], [dict(tokens=[1, 2])], src[:1], src[1])

    def test_orphan_capture_never_counts_as_a_completed_record(self):
        with tempfile.TemporaryDirectory() as name:
            directory = Path(name)
            for rid, suffixes in [("1", ("BEGIN", "CAPTURE", "COMPLETE")), ("2", ("BEGIN",))]:
                for suffix in suffixes:
                    (directory / (a.digest(rid.encode()) + "." + suffix + ".json")).touch()
            r.attempt_inventory(directory, ["1"], "2")
            (directory / (a.digest(b"2") + ".CAPTURE.json")).touch()
            with self.assertRaisesRegex(ValueError, "attempt evidence"):
                r.attempt_inventory(directory, ["1"], "2")


if __name__ == "__main__":
    unittest.main()
