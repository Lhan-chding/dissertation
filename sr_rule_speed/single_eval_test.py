"""Check lossless reuse with native endpoint resume, overlapping attempts and interrupted tails."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sr_rule_mechanism.runtime import evaluation, queue
from sr_rule_mechanism.runtime.evaluation_panels import sha
from sr_rule_speed import single_eval as imp


class ReuseTest(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.run = Path(self.tmp.name).resolve()
        self.cell = "A_TIES/b0/r1/C100"
        self.identity = dict(task="A_TIES", parent="b0", arm="C100", replicate=1,
                             step=24, state_binding="state", design_sha256="design")
        queue.write_json(self.run/"paths"/self.cell/"step-024/COMMIT.json",
                         dict(identity=self.identity, step=24, state_sha256="state", policy_sha256="policy"))
        self.target = self.run/"evaluation"/self.cell/"24"
        self.target.mkdir(parents=True)
        self.requests = {str(k):dict(request_key=str(k), seed=k) for k in range(4)}
        self.shards = [{k:self.requests[k] for k in ("0","1")}, {k:self.requests[k] for k in ("2","3")}]
        self.sources = []
        self.texts = {}
        for shard, requests in enumerate(self.shards):
            source = imp.shard_folder(self.run,"b0","C100",shard)/"attempt-42.jsonl"
            source.parent.mkdir(parents=True)
            for key, req in requests.items():
                raw = dict(tokens=[1,2], full_text="draw", finish_reason="eos", seed=req["seed"],
                           policy_sha256="policy", request_id=f"EVAL/{self.cell}/24/{key}")
                self.texts[key] = json.dumps(dict(endpoint=self.identity, request=req, raw=raw, score=dict(S=1)))+"\n"
            source.write_text("".join(self.texts[k] for k in requests)+'{"partial"')
            self.sources.append(source)
            rec=source.parent/"RECEIPT.json"
            queue.write_json(rec,dict(endpoint=self.identity, count=2, shard=shard,
                                      panel="AUTH_MAIN",attempts={source.name:sha(source)}))
            task=f"main24/{self.cell}/{shard:02d}"
            queue.write_json(self.run/"queue/done"/queue.key(task),dict(id=task,receipt=str(rec),sha256=sha(rec)))

    def prepare(self):
        with patch.object(evaluation,"request_subset",return_value=self.requests.values()):
            return imp.import_endpoint(self.run,"b0","C100",self.shards,"design")

    def test_partial_overlap_hardlinks_and_reentry(self):
        original=self.target/"attempt-early.jsonl"
        original.write_text(self.texts["2"])
        for _ in range(2):
            self.assertEqual(self.prepare(),4)
            self.assertEqual(evaluation._durable_rows(self.target,self.identity,self.requests),set(self.requests))
        self.assertTrue(os.path.samefile(self.sources[0], self.target/"attempt-main24-00-attempt-42.jsonl"))
        subset=self.target/"attempt-main24-01-attempt-42.jsonl"
        self.assertEqual(subset.read_text(),self.texts["3"])
        self.assertEqual(original.read_text(),self.texts["2"])
        self.assertFalse((self.target/"RECEIPT.json").exists())

    def test_rejects_conflict_and_corrupted_shard(self):
        original=self.target/"attempt-early.jsonl"
        original.write_text(self.texts["0"].replace('"draw"', '"different draw"'))
        with self.assertRaisesRegex(ValueError,"Conflicting evaluation answer"):
            self.prepare()
        original.unlink()
        self.sources[1].write_text(self.sources[1].read_text()+"changed")
        with self.assertRaisesRegex(ValueError,"Changed phase-24 attempt"):
            self.prepare()
        self.assertFalse((self.target/"attempt-main24-01-attempt-42.jsonl").exists())


if __name__=="__main__":
    unittest.main()
