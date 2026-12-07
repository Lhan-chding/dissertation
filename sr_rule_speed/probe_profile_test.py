import json
import os
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sr_rule_speed import activation, probe_profile as p


class SecondaryHardwareTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run_dir = Path(tmp.name)
        self.design = {"bundle":"/frozen/bundle","sources":{"runtime/backend.py":"frozen-baseline"}}
        p.write_json(self.run_dir/"DESIGN_FREEZE.json", self.design)
        self.names = [f"NVIDIA {name}" for name in sorted(p.SKUS, reverse=True)]
        self.target = dict(name=self.names[1], capability=[12,0], torch="2.8", cuda="12.8",
                           total_memory=98_000_000_000, transformers="4")
        self.primary = dict(status="PASS", eligible=True, profile="cached", torch_version="2.8",
                            hardware={"gpu_names":[self.names[0]]}, speedup=2.0,
                            policy_sha256="frozen-start",design_sha256=p.sha(self.run_dir/"DESIGN_FREEZE.json"),
                            source_sha256=p.sha(p.HERE/"probe.py"),benchmark_sha256=p.sha(p.HERE/"probe_benchmark.py"),
                            baseline_sha256="frozen-baseline")
        receipt=self.run_dir/"primary.json"
        p.write_json(receipt,self.primary)
        self.sha=p.sha(receipt)
        p.write_json(self.run_dir/"speed/ACTIVATION.json",dict(design_sha256=self.primary["design_sha256"],
                    features={"probe":dict(receipt=str(receipt),sha256=self.sha)}))
        p.arm(self.run_dir)
        self.report = self.primary | dict(repeats=1,hardware={"gpu_names":[self.target['name']]},
                                         panels=[{"family_set":n} for n in ("small","wide","serialization")],
                                         **{k:0.0 for k in p.BOUNDS})

    def test_only_matching_sm_and_specific_alternate_sku(self):
        self.assertTrue(p.eligible(self.primary,self.target))
        for change in [dict(capability=[9,0]),dict(torch="other"),dict(name=self.names[0]),dict(name="unrelated")]:
            self.assertFalse(p.eligible(self.primary,self.target|change))
        for change in [dict(token_max_abs=0.01),dict(speedup=1.01),dict(policy_sha256="other"),dict(repeats=0)]:
            self.assertFalse(p.passed(self.report|change,self.primary,self.target))

    def test_one_measurement_and_hardware_specific_activation(self):
        def child(cmd,**_):
            self.assertEqual(cmd[cmd.index('--repeats')+1],'1')
            p.write_json(Path(cmd[-1]),self.report)
            return CompletedProcess(cmd,0)
        with (patch.dict(os.environ,{'SLURM_JOB_ID':'119','CUDA_VISIBLE_DEVICES':'0','SLURM_JOB_END_TIME':''}),
              patch.object(p,'device',return_value=self.target),patch.object(p.subprocess,'run',side_effect=child) as call):
            first=p.maybe_profile(self.run_dir)
            self.assertEqual(first['primary_sha256'],self.sha)
            self.assertEqual(first,p.maybe_profile(self.run_dir))
            call.assert_called_once()
            from sr_rule_mechanism.runtime import probes
            with (patch.object(activation,'compatible_profile',return_value=False),
                  patch.object(activation,'module_at') as candidate,
                  patch.object(probes,'compact',side_effect=json.dumps)):
                self.assertFalse(activation.activate('probe',self.run_dir,self.design))
                self.assertTrue(activation.activate('probe',self.run_dir,self.design,first))
                self.assertEqual(json.loads(probes.compact({'code':{}}))['code']['probe_profile_receipt'],
                                 first['receipt_sha256'])
                candidate.return_value.enable.assert_called_once()
            marker=next((self.run_dir/'speed/probe_profiles').glob('*/RESULT.json'))
            data=json.loads(marker.read_text())
            Path(data['receipt']).write_text('{}')
            self.assertIsNone(p.maybe_profile(self.run_dir))

    def test_busy_or_ineligible_worker_keeps_science_available(self):
        with (patch.dict(os.environ,{'SLURM_JOB_ID':'119','CUDA_VISIBLE_DEVICES':'0'}),
              patch.object(p,'device',return_value=self.target),patch.object(p,'take_lock',return_value=None),
              patch.object(p.subprocess,'run') as child):
            self.assertIsNone(p.maybe_profile(self.run_dir))
            with patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'0,1'}):
                self.assertIsNone(p.maybe_profile(self.run_dir))
            child.assert_not_called()


if __name__=='__main__':
    unittest.main()
