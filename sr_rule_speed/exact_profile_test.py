import json
import os
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sr_rule_speed import activation, exact_profile as p
from sr_rule_speed.eval_exact_benchmark import MAX_Q,SERVER


class ExactProfileTest(unittest.TestCase):
    def setUp(self):
        owned=TemporaryDirectory()
        self.addCleanup(owned.cleanup)
        root=Path(owned.name)
        self.run_dir=root/'run'
        base=root/'original'/'eval'
        p.write_json(base/'result.json',{'batch_size':2})
        groups=[]
        for i in range(4):
            raw=base/f'{i}-baseline.json'
            p.write_json(raw,{'seed':i})
            groups.append(dict(saved_baseline_sha256=p.sha(raw),checks=[
                dict(passed=True,bit_exact_logprobs=True) for _ in range(2)]))
        p.write_json(self.run_dir/'DESIGN_FREEZE.json',dict(bundle='/bundle'))
        pin=dict(receipt=str(base/'result.json'),sha256=p.sha(base/'result.json'))
        p.write_json(self.run_dir/'speed/BENCHMARK_STATUS.json',dict(directory=str(base.parent),results={'eval':pin}))
        device=dict(capability=[12,0],cuda='13.0',transformers='5.14.1',torch='2.13',name=SERVER)
        primary=dict(schema=activation.EXACT_EVAL_SCHEMA, status='PASS', speedup=1.2,
                     tested_divergence=True,tested_complete_sharing=True,all_bit_exact=True,batch_size=2,
                     groups=groups,design_sha256=p.sha(self.run_dir/'DESIGN_FREEZE.json'),
                     source_sha256=p.sha(p.HERE/'eval_exact.py'),benchmark_sha256=p.sha(p.HERE/'eval_exact_benchmark.py'),
                     dispatch_sha256=p.sha(p.HERE/'eval_batch.py'),bindings_sha256='bindings',
                     prior_receipt_sha256=pin['sha256'],inputs_sha256='inputs',policy_sha256='state',device=device)
        primary_path=root/'primary.json'
        p.write_json(primary_path,primary)
        p.write_json(self.run_dir/'speed/ACTIVATION.json',dict(design_sha256=primary['design_sha256'],
                   features=dict(eval=dict(receipt=str(primary_path),sha256=p.sha(primary_path)))))
        p.arm(self.run_dir)
        self.target=device | dict(name=MAX_Q)
        self.report=primary | dict(device=self.target,device_comparison_mode='fresh_blackwell_peer',
                                   baseline_timing_scope='fresh matched singleton',formal_requests_written=0)

    def test_once_and_local_receipt_selects_workstation_implementation(self):
        def measure(cmd,**kw):
            self.assertIn('--fresh-baseline',cmd)
            out=Path(cmd[cmd.index('--out')+1])
            self.assertFalse(out.is_relative_to(self.run_dir))
            p.write_json(out/'result.json',self.report)
            return CompletedProcess(cmd,0)
        with (patch.dict(os.environ,dict(CUDA_VISIBLE_DEVICES='1',SLURM_JOB_ID='1234',SLURM_JOB_END_TIME='')),
              patch.object(p,'device',return_value=self.target|dict(total_memory=98_000_000_000)),
              patch.object(p.subprocess,'run',side_effect=measure) as child):
            selected=p.maybe_profile(self.run_dir)
            self.assertEqual(selected,p.maybe_profile(self.run_dir))
            child.assert_called_once()
            with patch.object(activation,'module_at') as module:
                self.assertTrue(activation.activate('eval',self.run_dir,{},exact_profile=selected))
                module.return_value.enable.assert_called_once_with(Path(selected['receipt']))
            self.assertEqual(json.loads(Path(selected['receipt']).read_text())['device']['name'],MAX_Q)
            p.write_json(Path(selected['receipt']),{})
            self.assertIsNone(p.maybe_profile(self.run_dir))
            child.assert_called_once()

    def test_same_sku_incompatible_environment_and_busy_slot_never_run(self):
        with (patch.dict(os.environ,dict(CUDA_VISIBLE_DEVICES='0',SLURM_JOB_ID='1234')),
              patch.object(p.subprocess,'run') as child):
            for device in (self.target|dict(name=SERVER), self.target|dict(cuda='12'),self.target|dict(capability=[9,0])):
                with patch.object(p,'device',return_value=device):
                    self.assertIsNone(p.maybe_profile(self.run_dir))
            with patch.object(p,'device',return_value=self.target),patch.object(p,'take_lock',return_value=None):
                self.assertIsNone(p.maybe_profile(self.run_dir))
            child.assert_not_called()


if __name__=='__main__':
    unittest.main()
