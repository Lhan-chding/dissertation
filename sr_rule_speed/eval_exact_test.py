"""Small CPU regressions for fork state, independent draws and physical accounting."""
import unittest
from types import SimpleNamespace

import torch

from sr_rule_speed.eval_exact import sample_pair
from sr_rule_speed.eval_exact_benchmark import compare_rows


class Model(torch.nn.Module):
    def get_base_model(self):
        return self

    def forward(self,input_ids,past_key_values):
        value=int(input_ids.item())
        past_key_values['history'].append(value)
        past_key_values['state'].mul_(.85).add_(value*.1)
        recurrent=past_key_values['state'].item()
        logits=torch.tensor([[[.8+recurrent*.07,.6+recurrent*.13,.1-recurrent*.13]]])
        return SimpleNamespace(logits=logits,past_key_values=past_key_values)


class Backend:
    def __init__(self):
        self.model=Model()

    def generate(self,public,seed,seeds):
        torch.manual_seed(seed)
        cache={'history':[],'state':torch.tensor(1.)}
        token=9; tokens=[]; logps=[]
        for _ in range(12):
            out=self.model(input_ids=torch.tensor([[token]]),past_key_values=cache)
            cache=out.past_key_values
            raw=out.logits[:,-1,:]
            token=int(torch.multinomial(raw.softmax(-1),1).item())
            tokens.append(token); logps.append(float(raw.log_softmax(-1)[0,token]))
            if token==2:
                break
        return [dict(seed=seed,draw_seed=seed,group_seed=seed,seed_semantics='native',
                     finish_reason='balanced' if token==2 else 'length',generated_text='}',
                     full_text='{}',assistant_prefill='{',generation_seconds=1.0,group_size=1,
                     tokens=tokens,raw_tokens=tokens,completion_token_count=len(tokens),
                     generation_status='COMPLETE',technical_validation_errors=[],sampler_logprobs=logps,
                     sampler_logprob_source='actual_generate_raw_logits_selected_token')]


class ExactForkTests(unittest.TestCase):
    def test_branch_and_full_share_match_native(self):
        backend=Backend()
        engine=SimpleNamespace(backend=backend,model=backend.model,runtime=SimpleNamespace(torch=torch))
        public=dict(prompt='q',image_file='x',image_sha256='x',assistant_prefill='{')
        found=set()
        for left,right in ((1,2),(1,3),(4,8)):
            pairs=[('a',left),('b',right)]
            old=[dict(backend.generate(public,s,[s])[0],request_id=key) for key,s in pairs]
            new=sample_pair(engine,public,'.',pairs)
            for a,b in zip(old,new):
                self.assertEqual(compare_rows(a,b),[])
            stats=new[0]['prefix_fork']
            if stats['full_trajectory_shared']:
                self.assertEqual(stats['sibling_native_forwards'],0)
                self.assertEqual(stats['repeated_prefix_rng_draws'],0)
                found.add('full')
            elif stats['shared_prefix_tokens']>0:
                self.assertEqual(stats['cache_snapshots'],1)
                self.assertEqual(stats['repeated_prefix_rng_draws'],stats['shared_prefix_tokens']+1)
                self.assertEqual(stats['sibling_native_forwards']+stats['sibling_reused_native_logits'],
                                 len(new[1]['tokens']))
                found.add('fork')
            else:
                found.add('first')
            if len(found)==3:
                break
        self.assertEqual(found,{'full','fork','first'})


if __name__=='__main__':
    unittest.main()
