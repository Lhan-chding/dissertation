"""CPU regression checks for draw scheduling across retries and RAW comparisons."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from sr_rule_speed import eval_batch
from sr_rule_speed.eval_batch import _Session
from sr_rule_speed.eval_benchmark import compare


class EvalBatchChecks(unittest.TestCase):
    identity=dict(task='A_TIES',parent='b0',replicate=1,arm='M50',step=24)
    public=dict(prompt='question',assistant_prefill='{',image_file='image.png',image_sha256='sha')
    prefix='EVAL/A_TIES/b0/r1/M50/24/'

    def test_resume_uses_only_pending_matching_draws(self):
        rows={f'{view}/{i}':dict(root_id='r',view=view,seed=100*side+i)
              for side,view in enumerate(('chart','list')) for i in range(4)}
        rows['dev/0']=dict(root_id='d',view='chart',seed=901)
        session=_Session(dict(batch_size=2,device={}))
        session.prime(self.identity,rows,{'chart/1','list/2','list/3'})
        keys={key:[p[0] for p in pairs] for key,pairs in session.by_id.items()}
        self.assertEqual(keys,{self.prefix+'chart/0':[self.prefix+'chart/0',self.prefix+'chart/2'],
                               self.prefix+'list/0':[self.prefix+'list/0',self.prefix+'list/1']})
        calls=[]
        def run_many(engine,request,root,pairs):
            calls.append(list(pairs))
            return [dict(request_id=key,seed=seed,model_input={k:self.public[k] for k in
                         ('prompt','image_file','image_sha256')},assistant_prefill='{') for key,seed in pairs]
        session.device_checked=True
        single=[]
        def singleton(engine,request,root,seed):
            single.append(seed)
            return {'request_id':request['request_id'],'seed':seed}
        with patch('sr_rule_speed.eval_batch.sample_many',run_many):
            for key,row in rows.items():
                if key in ('chart/1','list/2','list/3'):
                    continue
                uid=self.prefix+key
                raw=session.sample(SimpleNamespace(),dict(self.public,request_id=uid),None,row['seed'],singleton)
                self.assertEqual((uid,row['seed']),(raw['request_id'],raw['seed']))
        self.assertEqual(len(calls),2)
        self.assertEqual(single,[3,901])
        self.assertFalse(session.ready)

    def test_only_qualified_widths_are_used(self):
        sizes=[4,3,2,1]
        rows={f'{n}/{i}':dict(root_id=str(n),view='chart',seed=n*10+i)
              for n in sizes for i in range(4)}
        seen={f'{n}/{i}' for n in sizes for i in range(n,4)}
        for profile,expected in [(dict(batch_sizes=[4,2]),[[4],[2],[2],[]]),
                                 (dict(batch_size=4),[[4],[],[],[]]),
                                 (dict(batch_size=2),[[2,2],[2],[2],[]])]:
            session=_Session(profile)
            session.prime(self.identity,rows,seen)
            for n,widths in zip(sizes,expected):
                groups=[len(group) for k,group in session.by_id.items() if k.startswith(self.prefix+f'{n}/')]
                self.assertEqual(groups,widths)
            grouped=[key for group in session.by_id.values() for key,_ in group]
            self.assertEqual(len(grouped),len(set(grouped)))
            self.assertFalse({self.prefix+k for k in seen}.intersection(grouped))

    def test_multi_width_checks_both_pass_receipts(self):
        shared=dict(schema=eval_batch.SCHEMA,status='PASS',source_sha256=eval_batch.source_sha(),
                    benchmark_sha256='bench',design_sha256='design',bindings_sha256='bindings',
                    device={'name':'test'},parent='b0',policy_sha256='policy',inputs_sha256='cases',
                    all_comparisons_pass=True,varied_completion_lengths=True,observed_padding=True,
                    all_logprobs_within_tolerance=True,tolerances=dict(atol=eval_batch.ATOL,rtol=eval_batch.RTOL),
                    authority_coverage=['A_TIES/chart','A_TIES/list','B_VALUES/chart','B_VALUES/report'],
                    speedup=2,timings=dict(baseline_seconds=4,candidate_seconds=2))
        with TemporaryDirectory() as temp:
            two,four,combined=[Path(temp)/name for name in ('two.json','four.json','combined.json')]
            two.write_text(json.dumps(dict(shared,batch_size=2)))
            four.write_text(json.dumps(dict(shared,batch_size=4)))
            self.assertEqual(eval_batch.combine_receipts(two,four,combined),combined.resolve())
            self.assertEqual(eval_batch.validate_receipt(combined)['batch_sizes'],[4,2])
            four.write_text(json.dumps(dict(shared,batch_size=4,status='FALLBACK')))
            with self.assertRaises(ValueError):
                eval_batch.combine_receipts(two,four,combined)
            with self.assertRaises(ValueError):
                eval_batch.validate_receipt(combined)
            self.assertEqual(eval_batch.validate_receipt(two)['batch_size'],2)

    def test_mismatched_pad_and_diff_are_detected(self):
        old=dict(tokens=[1,2],sampler_logprobs=[-2.,-1.],backend_padding_count=0,
                 backend_sequence_tokens=[1,2],finish_reason='balanced',request_id='r',seed=7)
        new=dict(old,execution_batch_size=2,execution_batch_row=0,
                 backend_sequence_tokens=[1,2,0],backend_padding_count=1)
        self.assertTrue(compare(old,new,pad=0)['passed'])
        self.assertFalse(compare(old,dict(new,backend_sequence_tokens=[1,2,3]),pad=0)['passed'])
        self.assertFalse(compare(old,dict(new,sampler_logprobs=[-2.,-.9]),pad=0)['passed'])


if __name__=='__main__':
    unittest.main()
