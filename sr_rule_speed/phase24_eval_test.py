"""Exercise the held-out panel partition and resumable isolated shard receipt."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sr_rule_speed import phase24_eval as ev


class MainShardTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name).resolve()
        self.design = self.run_dir / "evaluation/freeze"
        self.design.mkdir(parents=True)
        self.rows = [dict(task="A_TIES", panel="AUTH_MAIN", root_id=f"root-{i:03d}",
                          view=v, draw=d, seed=i*8+4*(v=="list")+d, request_key=f"{i}/{v}/{d}")
                     for i in range(256) for v in ("chart", "list") for d in range(4)]
        path = self.design / "requests.jsonl"
        path.write_text("".join(json.dumps(x)+"\n" for x in self.rows+[dict(self.rows[0],panel="DEV")]))
        manifest = {"files":{"requests.jsonl":ev.sha(path)}}
        (self.design / "FREEZE.json").write_text(json.dumps(manifest))
        self.freeze = dict(evaluation_manifest=manifest, bundle="bundle")

    def test_disjoint_and_seed_complete(self):
        groups = [ev.shard_requests(self.design, shard) for shard in range(8)]
        self.assertEqual(set().union(*groups), {r["request_key"] for r in self.rows})
        self.assertEqual([len(g) for g in groups], [256]*8)
        for group in groups:
            self.assertEqual(len({r["root_id"] for r in group.values()}),32)
        self.assertEqual([r for g in groups for r in g.values()],self.rows)

    def test_resume_preserves_original_attempt_and_rejects_changed_endpoint(self):
        rel = Path("A_TIES/b0/r1/C100")
        ckpt = self.run_dir / "paths" / rel / "step-024"
        ckpt.mkdir(parents=True)
        (ckpt / "state.pt").write_bytes(b"test-policy")
        ident = dict(task="A_TIES", parent="b0", arm="C100", replicate=1)
        marker = dict(identity=ident,step=24,state_sha256=ev.sha(ckpt/"state.pt"),policy_sha256="policy")
        (ckpt/"COMMIT.json").write_text(json.dumps(marker))
        folder = ev.shard_folder(self.run_dir,"b0","C100",0)
        folder.mkdir(parents=True)
        ident.update(step=24,state_binding=marker["state_sha256"],design_sha256=ev.sha(self.design/"FREEZE.json"))
        first = self.rows[0]
        old = json.dumps(dict(endpoint=ident,request=first,raw={},score={}))+"\n"+'{"interrupt":'
        (folder/"attempt-1.jsonl").write_text(old)

        def fill(run, freeze, out, design, identity, policy, checkpoint, requests, seen):
            self.assertEqual(seen,{first["request_key"]})
            with (out/"attempt-2.jsonl").open("x") as stream:
                for k,r in requests.items():
                    if k not in seen:
                        stream.write(json.dumps(dict(endpoint=identity,request=r,raw={},score={}))+"\n")
        with (patch.object(ev.activation,"verify_run",return_value=self.freeze),
              patch.object(ev.activation,"requested_benchmark"),patch.object(ev.activation,"activate"),
              patch.object(ev,"generate",side_effect=fill) as generation):
            report = ev.execute(self.run_dir,"b0","C100",0)
            self.assertEqual(ev.execute(self.run_dir,"b0","C100",0),report)
            self.assertEqual(generation.call_count,1)
            self.assertEqual((folder/"attempt-1.jsonl").read_text(),old)
            self.assertEqual(report["count"],256)
            self.assertEqual(report["endpoint"],ident)
            self.assertFalse((self.run_dir / "evaluation" / rel / "24/RECEIPT.json").exists())
            (ckpt/"state.pt").write_bytes(b"wrong")
            with self.assertRaisesRegex(ValueError,"checkpoint"):
                ev.execute(self.run_dir,"b0","C100",0)


if __name__ == "__main__":
    unittest.main()
