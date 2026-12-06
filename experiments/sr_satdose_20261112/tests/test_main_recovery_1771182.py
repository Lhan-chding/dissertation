"""The 1771182 recovery must never silently regenerate or discard evidence."""

import copy
import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

MODULE = Path(__file__).resolve().parents[1] / "execution/satdose_recover_main_1771182.py"
spec = importlib.util.spec_from_file_location("main_recovery_1771182", MODULE)
r = importlib.util.module_from_spec(spec)
spec.loader.exec_module(r)


class PrefixTests(unittest.TestCase):
    def setUp(self):
        self.manifest = [dict(request_id=f"frozen/{i}", seed=10000 + i) for i in range(256)]
        self.entries = []
        for i, row in enumerate(self.manifest, 1):
            stem = hashlib.sha256(row["request_id"].encode()).hexdigest()
            kinds = ("BEGIN", "CAPTURE", "COMPLETE") if i <= 86 else ("BEGIN",) if i == 87 else ()
            records = {
                kind: dict(
                    path=str(
                        (r.OLD / "endpoint" / (stem + "." + kind + ".json")).relative_to(r.ROOT)
                    ),
                    sha256="0" * 64,
                    bytes=123,
                )
                for kind in kinds
            }
            self.entries.append(dict(ordinal_1based=i, **row, records=records))
        self.auth = dict(
            failed_job=1771182,
            request_id=self.manifest[86]["request_id"],
            retry_interrupted_request=True,
        )

    def test_model_endpoint_matches_original_binding_including_experiment(self):
        selection = dict(experiment_id="SR-SATDOSE-1-20261112", **r.SELECTION, scope="MAIN")
        identity = r.model_endpoint(selection, "policy", "reference")
        self.assertEqual(
            identity,
            dict(
                experiment_id="SR-SATDOSE-1-20261112",
                start_seed=11032,
                arm="T1",
                step=16,
                policy_sha256="policy",
                reference_sha256="reference",
            ),
        )
        self.assertEqual(selection["scope"], "MAIN")

    def test_original_prefix_then_only_named_retry_and_remaining_frozen_order(self):
        original = copy.deepcopy(self.entries)
        ids = r.verify_prefix(self.manifest, self.entries, self.auth)
        self.assertEqual(ids[:86], [v["request_id"] for v in self.manifest[:86]])
        self.assertEqual(ids[86], self.auth["request_id"])
        self.assertEqual(len(set(ids[86:])), 170)
        self.assertEqual(self.entries, original)

    def test_requires_explicit_exactly_named_retry(self):
        for auth in (
            {},
            dict(self.auth, retry_interrupted_request=1),
            dict(self.auth, request_id="frozen/87"),
            dict(self.auth, failed_job=1),
        ):
            with self.subTest(auth=auth), self.assertRaisesRegex(ValueError, "authorization"):
                r.verify_prefix(self.manifest, self.entries, auth)

    def test_partial_or_additional_evidence_cannot_be_replayed(self):
        for ordinal, kind, present in (
            (1, "COMPLETE", False),
            (86, "CAPTURE", False),
            (87, "CAPTURE", True),
            (88, "BEGIN", True),
        ):
            entries = copy.deepcopy(self.entries)
            if present:
                entries[ordinal - 1]["records"][kind] = {}
            else:
                del entries[ordinal - 1]["records"][kind]
            with (
                self.subTest(ordinal=ordinal),
                self.assertRaisesRegex(ValueError, "Partial evidence"),
            ):
                r.verify_prefix(self.manifest, entries, self.auth)

    def test_wrong_path_reorder_and_seed_drift_block(self):
        for what in ("path", "order", "seed", "repeated"):
            entries = copy.deepcopy(self.entries)
            manifest = copy.deepcopy(self.manifest)
            if what == "path":
                entries[0]["records"]["BEGIN"]["path"] = "../../other"
            if what == "order":
                entries[1], entries[2] = entries[2], entries[1]
            if what == "seed":
                entries[-1]["seed"] += 1
            if what == "repeated":
                manifest[1]["request_id"] = manifest[0]["request_id"]
            with self.subTest(what=what), self.assertRaises(ValueError):
                r.verify_prefix(manifest, entries, self.auth)

    def test_original_tree_detects_any_extra_file_even_with_right_response_counts(self):
        with tempfile.TemporaryDirectory() as d, patch.object(r, "OLD", Path(d).resolve()):
            p = r.OLD / "RAW.jsonl"
            p.write_bytes(b"ORIGINAL")
            evidence = {
                "original_files": {
                    "RAW.jsonl": {
                        "path": "RAW.jsonl",
                        "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                        "bytes": 8,
                    }
                }
            }
            m = SimpleNamespace(bound=lambda ref: r.OLD / ref["path"])
            r.verify_original_files(m, evidence)
            (Path(d) / "new-unknown.BEGIN.json").touch()
            with self.assertRaisesRegex(ValueError, "inventory"):
                r.verify_original_files(m, evidence)

    def test_wrong_allocation_fails_before_writes(self):
        with tempfile.TemporaryDirectory() as d, patch.object(r, "BASE", Path(d)):
            m = Mock()
            m.read.return_value = dict(job_id=7777, job_name=r.JOB_NAME, admission={})
            m.first_two._allocation.return_value = dict(
                job_id="7778", observation={"JobName": r.JOB_NAME}
            )
            with self.assertRaisesRegex(ValueError, "Slurm"):
                r.execute(dict(m=m, parallel=Mock(), admission_ref={}))
            self.assertEqual(list(Path(d).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
