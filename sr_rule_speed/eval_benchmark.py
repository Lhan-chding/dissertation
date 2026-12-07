"""Compare native singleton and batched frozen A/B evaluation inputs in an isolated run."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

from . import eval_batch


def rows(file):
    with file.open() as stream:
        for line in stream:
            yield json.loads(line)


def write(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\n')
    os.replace(tmp,path)


def compare(old,new,pad):
    additional={'execution_batch_size','execution_batch_row'}
    variable={'backend_padding_count','backend_sequence_tokens','seed_semantics',
              'generation_seconds','sampler_logprobs',*additional}
    different=[k for k in old if k not in variable and old[k]!=new.get(k)]
    same_tokens=old['tokens']==new['tokens']
    errors=[abs(x-y) for x,y in zip(old['sampler_logprobs'],new['sampler_logprobs'])]
    pad_count=new['backend_padding_count']
    padded=new['backend_sequence_tokens']
    within=same_tokens and len(errors)==len(old['tokens'])==len(new['sampler_logprobs']) and all(
        diff <= eval_batch.ATOL + eval_batch.RTOL * abs(ref)
        for diff,ref in zip(errors,old['sampler_logprobs']))
    schema=set(new)==set(old)|additional
    valid_padding=(padded[:len(new['tokens'])]==new['tokens'] and
                   pad_count==len(padded)-len(new['tokens']) and
                   all(token==pad for token in padded[len(new['tokens']):]))
    return dict(request_id=old['request_id'],seed=old['seed'],schema_matches=schema,
                different_fields=different,padding_valid=valid_padding,padding=pad_count,
                baseline_tokens=len(old['tokens']),candidate_tokens=len(new['tokens']),
                finish_before=old['finish_reason'],finish_after=new['finish_reason'],tokens_match=same_tokens,
                logprob_max_error=max(errors,default=0.) if same_tokens else None,
                logprob_mean_error=math.fsum(errors)/len(errors) if same_tokens and errors else None,
                logprobs_within_tolerance=within,passed=schema and not different and valid_padding and within)


def bench(bundle,run,bindings,out,*,batch_size=2,parent='b0',case_index=0):
    import torch
    from sr_rule_mechanism.runtime.evaluation_panels import sha
    from sr_rule_mechanism.runtime.training_backend import Engine
    from sr_rule_mechanism.runtime.training import validate_raw
    from sr_rule_mechanism.runtime.scorer import score_response
    bundle,run,bindings,out=map(lambda p:Path(p).resolve(),(bundle,run,bindings,out))
    if out.is_relative_to(run) or out.is_relative_to(bundle) or out.is_relative_to(bindings):
        raise ValueError('Benchmark output must be separate from the scientific run and bundle')
    out.mkdir(parents=True,exist_ok=False)
    report=dict(schema=eval_batch.SCHEMA,status='IN_PROGRESS',source_sha256=eval_batch.source_sha(),
                batch_size=batch_size,device=eval_batch.device_identity(torch),
                slurm_job=os.environ.get('SLURM_JOB_ID'),bindings_sha256=sha(bindings),
                design_sha256=sha(run/'DESIGN_FREEZE.json'),
                parent=parent,benchmark_sha256=sha(Path(__file__)),formal_requests_written=0)
    write(out/'STATUS.json',report)
    try:
        design=run/'evaluation/freeze'
        config=json.loads((design/'FREEZE.json').read_text())
        from collections import defaultdict
        for name in ('cases.jsonl','requests.jsonl'):
            if sha(design/name)!=config['files'][name]:
                raise ValueError('Unbound evaluation design file: '+name)
        # Two preselected roots cover both authorities and task families. Use
        # multiview panels for physical width 2, and AUTH_MAIN for width 4.
        targets = ([('A_TIES','PROTOCOL',['selected_first_chart','selected_first_list']),
                    ('B_VALUES','SWAPS',['chart_beta_chart','chart_beta_report'])] if batch_size==2 else
                   [('A_TIES','AUTH_MAIN',['chart','list']),('B_VALUES','AUTH_MAIN',['chart','report'])])
        scientific=defaultdict(list)
        for r in rows(design/'requests.jsonl'):
            scientific[r['task'],r['panel'],r['root_id'],r['view']].append(r)
        cases={(r['root_id'],r['view']):r['materialized'] for r in rows(design/'cases.jsonl')}
        engine=Engine(bundle,bindings,parent,out,2026120791,'EVAL_BATCH_TECHNICAL')
        report.update(policy_sha256=engine.backend.policy_sha256,inputs_sha256=sha(design/'cases.jsonl'),
                      tolerances=dict(atol=eval_batch.ATOL,rtol=eval_batch.RTOL),
                      numeric_reference='locked_dependencies/native_files/sr_f6/numerical_replay.py:34,245')
        def timed(fn):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            output=fn()
            torch.cuda.synchronize()
            return output,time.monotonic()-start,torch.cuda.max_memory_allocated()
        results=[]; groups=[]; covered=set()
        for task,panel,views in targets:
            root_id=sorted({key[2] for key in scientific if key[:2]==(task,panel)})[case_index]
            for view in views:
                requests=sorted(scientific[task,panel,root_id,view],key=lambda r:r['draw'])
                if len(requests)!=batch_size:
                    raise ValueError('Wrong number of frozen draws in benchmark view')
                item=cases[root_id,view]
                public={k:item[k] for k in ('prompt','assistant_prefill','image_file','image_sha256')}
                pairs=[('BENCH/'+r['request_key'],r['seed']) for r in requests]
                engine.prepare(public,design)
                # Candidate runs first to avoid claiming the cold-start cost as a speedup.
                candidate,batched,bmem=timed(lambda:eval_batch.sample_many(engine,public,design,pairs))
                prefix=f'{task}-{panel}-{view}'
                write(out/(prefix+'-candidate.json'),candidate)
                baseline,serial,smem=timed(lambda:[engine.sample(dict(public,request_id=key),design,seed)
                                                    for key,seed in pairs])
                write(out/(prefix+'-baseline.json'),baseline)
                subset=[]
                for before,after in zip(baseline,candidate,strict=True):
                    validate_raw(before); validate_raw(after)
                    result=compare(before,after,engine.runtime.processor.tokenizer.pad_token_id)
                    def score(row):
                        return score_response(row['full_text'],item['private_case'],
                                              finish_reason=row['finish_reason'],bundle=bundle)
                    result['score_matches']=score(before)==score(after)
                    result['passed'] &= result['score_matches']
                    subset.append(result)
                results.extend(subset)
                covered.add(task+'/'+requests[0]['authority'])
                groups.append(dict(task=task,panel=panel,view=view,root_id=root_id,seeds=[s for _,s in pairs],
                                   image_sha256=item['image_sha256'], candidate_seconds=batched,baseline_seconds=serial,
                                   candidate_peak_bytes=bmem,baseline_peak_bytes=smem,
                                   padded=any(r['padding']>0 for r in subset),
                                   varied=len({r['candidate_tokens'] for r in subset})>1))
                write(out/'STATUS.json',dict(report,completed_groups=groups))
        serial=sum(g['baseline_seconds'] for g in groups)
        batched=sum(g['candidate_seconds'] for g in groups)
        covered_roots={g['root_id'] for g in groups if g['padded'] and g['varied']}
        varied=padded=len(covered_roots)==2
        exact=all(r['passed'] for r in results)
        report.update(status='PASS' if exact and varied and serial>batched else 'FALLBACK',
                      all_comparisons_pass=exact,varied_completion_lengths=varied,observed_padding=padded,
                      all_logprobs_within_tolerance=all(r['logprobs_within_tolerance'] for r in results),
                      scope=f'{batch_size} same root/view draws; singleton DEV unchanged',
                      timings=dict(candidate_seconds=batched,baseline_seconds=serial),speedup=serial/batched,
                      authority_coverage=sorted(covered),rows=results,groups=groups,
                      max_logprob_error=max((r['logprob_max_error'] for r in results
                          if r['logprob_max_error'] is not None),default=None))
        write(out/'result.json',report)
    except BaseException as exc:
        report.update(status='FALLBACK',error=f'{type(exc).__name__}: {exc}',speedup=None,timings=None)
        write(out/'result.json',report)
        write(out/'STATUS.json',report)
        raise
    write(out/'STATUS.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('bundle','run','bindings','out'):
        p.add_argument('--'+field,type=Path,required=True)
    p.add_argument('--batch-size',type=int,choices=(2,4),default=2)
    p.add_argument('--parent',choices=('b0','b1'),default='b0')
    p.add_argument('--case-index',type=int,choices=range(32),default=0)
    result=bench(**vars(p.parse_args()))
    print(json.dumps(result,ensure_ascii=False))
    return 0 if result['status']=='PASS' else 2


if __name__=='__main__':
    sys.exit(main())
