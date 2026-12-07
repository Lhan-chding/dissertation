"""Exercise exact registration migration, opt-in, cache identity and worker boundaries."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from sr_rule_mechanism.runtime import campaign, evaluation, probes, training
from sr_rule_speed import activation as a


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class ActivationTest(unittest.TestCase):
    def test_migrated_sources_are_exact_and_other_edits_fail(self):
        actual = campaign.source_files()
        frozen = actual | a.ORIGINAL
        self.assertIs(campaign.speed_runtime(), a)
        self.assertTrue(a.verified_sources(campaign.CODE, frozen, actual))
        for name in a.ORIGINAL:
            with self.subTest(name=name), TemporaryDirectory() as tmp:
                source = Path(tmp) / name
                source.parent.mkdir(parents=True)
                source.write_bytes((campaign.CODE / name).read_bytes() + b'\n# changed\n')
                self.assertFalse(a.verified_sources(Path(tmp), {name: frozen[name]}, {name: a.digest(source)}))
        self.assertFalse(a.verified_sources(campaign.CODE, frozen, actual | {'runtime/new.py':'x'}))

    def test_fallback_and_pinned_launch(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            write(run/'DESIGN_FREEZE.json', {})
            design = a.digest(run/'DESIGN_FREEZE.json')
            self.assertFalse(a.activate('probe', run, {}))
            path = run/'result.json'
            marker = run/'speed/ACTIVATION.json'
            freeze = {'sources': {'runtime/backend.py':'base'}}
            result = dict(status='PASS', eligible=True, profile='cached', speedup=2, design_sha256=design,
                          source_sha256=a.digest(a.SPEED/'probe.py'), baseline_sha256='base',
                          benchmark_sha256=a.digest(a.SPEED/'probe_benchmark.py'))
            def publish(data):
                write(path, data)
                write(marker, dict(design_sha256=design,
                                   features={'probe':dict(receipt=str(path), sha256=a.digest(path))}))
            publish(dict(status='FALLBACK'))
            self.assertFalse(a.activate('probe',run,freeze))
            publish(result)
            with patch.object(a,'compatible_profile',return_value=True), patch.object(a,'module_at') as feature:
                self.assertTrue(a.activate('probe',run,freeze))
                feature.return_value.enable.assert_called_once_with()
            with patch.object(a,'compatible_profile',return_value=False):
                self.assertFalse(a.activate('probe',run,freeze))
            write(path, result | {'status':'FALLBACK'})
            with self.assertRaisesRegex(ValueError,'receipt'):
                a.activate('probe',run,freeze)
            publish(result | {'source_sha256':'other'})
            with self.assertRaisesRegex(ValueError,'source'):
                a.activate('probe',run,freeze)

    def test_exact_candidate_has_independent_receipt_and_dispatch_pins(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            write(run/'DESIGN_FREEZE.json', {})
            design = a.digest(run/'DESIGN_FREEZE.json')
            report = dict(schema=a.EXACT_EVAL_SCHEMA, status='PASS', speedup=1.3, design_sha256=design,
                          source_sha256=a.digest(a.SPEED/'eval_exact.py'),
                          benchmark_sha256=a.digest(a.SPEED/'eval_exact_benchmark.py'),
                          dispatch_sha256=a.digest(a.SPEED/'eval_batch.py'))
            path = run/'exact-result.json'
            def publish(data):
                write(path,data)
                write(run/'speed/ACTIVATION.json',dict(design_sha256=design,features={
                    'eval':dict(receipt=str(path),sha256=a.digest(path))}))
            with patch.object(a,'module_at') as module:
                publish(report | {'status':'FALLBACK'})
                self.assertFalse(a.activate('eval',run,{}))
                module.assert_not_called()
                publish(report)
                self.assertTrue(a.activate('eval',run,{}))
                module.assert_called_once_with('eval_exact')
                module.return_value.enable.assert_called_once_with(path)
            publish(report | {'dispatch_sha256':'different'})
            with self.assertRaisesRegex(ValueError,'dispatcher'):
                a.activate('eval',run,{})
            publish(report | {'source_sha256':a.digest(a.SPEED/'eval_batch.py')})
            with self.assertRaisesRegex(ValueError,'source'):
                a.activate('eval',run,{})

    def test_exact_request_runs_before_scientific_entry_and_plain_jobs_continue(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            write(run/'speed/EXACT_REQUEST.json',dict(exact_alloc_sha256='module-pin'))
            write(run/'job.json',dict(run=str(run),run_root=str(run),op='probe'))
            for feature, entry in [('train',training),('eval',evaluation),('probe',probes)]:
                science = 'execute' if feature == 'probe' else 'main'
                args = ['run','--run',str(run)] if feature == 'eval' else ['--job-json',str(run/'job.json')]
                calls=[]
                with (self.subTest(feature=feature),patch.object(a,'verify_run',return_value={}),
                      patch.object(a,'digest',return_value='module-pin'),
                      patch.object(a,'activate',side_effect=lambda *args:calls.append('activate')),
                      patch.object(a,'module_at') as module,patch.object(probes,'file_sha',wraps=probes.file_sha),
                      patch.object(entry,science,side_effect=lambda *args:calls.append('science')),
                      patch('sys.argv',[feature,*args])):
                    module.return_value.maybe_exact.side_effect=lambda run:calls.append('benchmark')
                    a.launch(feature)
                    module.assert_called_once_with('exact_alloc')
                    self.assertEqual(calls,['benchmark','activate','science'])

    def test_formal_probe_uses_original_key_and_e1_stays_baseline(self):
        with TemporaryDirectory() as tmp:
            spec = Path(tmp)/'job.json'
            write(spec, dict(run=tmp,op='update'))
            source = 'runtime/probes.py'
            frozen = {'sources': {source: a.ORIGINAL[source]}}
            with (patch.object(a,'verify_run',return_value=frozen),patch.object(a,'activate') as activate,
                  patch.object(probes,'execute') as execute,patch.object(probes,'file_sha',wraps=probes.file_sha),
                  patch('sys.argv',['probes','--job-json',str(spec)])):
                a.launch('probe')
                self.assertEqual(probes.file_sha(probes.__file__),a.ORIGINAL[source])
                self.assertEqual(probes.file_sha(spec), hashlib.sha256(spec.read_bytes()).hexdigest())
                execute.assert_called_once_with(spec)
                activate.assert_not_called()

    def test_optional_benchmark_only_at_new_training_entry(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            spec = run/'job.json'
            write(spec,dict(run_root=str(run)))
            events=[]
            with (patch.object(a,'verify_run',return_value={}),
                  patch.object(a,'activate',side_effect=lambda *args:events.append('activate')),
                  patch.object(training,'main',side_effect=lambda:events.append('train')),
                  patch.object(a,'module_at') as module,patch('sys.argv',['training','--job-json',str(spec)])):
                module.return_value.maybe_benchmark.side_effect=lambda run:events.append('benchmark')
                a.launch('train')
                self.assertEqual(events,['activate','train'])
                write(run/'speed/BENCHMARK_REQUEST.json',dict(bench_alloc_sha256=a.digest(a.SPEED/'bench_alloc.py')))
                a.launch('train')
                self.assertEqual(events[-3:],['benchmark','activate','train'])


if __name__ == '__main__':
    unittest.main()
