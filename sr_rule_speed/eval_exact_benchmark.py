"""Time exact native prefix forks against the unchanged first-stage singleton RAW."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from sr_rule_mechanism.runtime.evaluation_panels import sha
from . import eval_exact
from .eval_benchmark import rows,write


SERVER='NVIDIA RTX PRO 6000 Blackwell Server Edition'
MAX_Q='NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition'


def device_mode(previous,current,fresh):
    """Only a local fresh baseline qualifies the two distinct cluster SKUs.

    >>> old=dict(name=SERVER,capability=[12,0],torch='t',transformers='h',cuda='13.0')
    >>> new=dict(old,name=MAX_Q)
    >>> device_mode(old,new,True),device_mode(old,new,False),device_mode(old,old,False)
    ('fresh_blackwell_peer', None, 'same_device')
    >>> all(device_mode(old,dict(new,**change),True) is None for change in
    ...     [dict(capability=[12,1]), dict(torch='other'), dict(cuda='12.0'),
    ...      dict(transformers='other'), dict(name='NVIDIA RTX PRO 6000 Blackwell Workstation Edition')])
    True
    """
    if previous==current:
        return 'same_device'
    if not fresh or {previous.get('name'),current.get('name')}!={SERVER,MAX_Q}:
        return None
    if not {'capability','torch','cuda','transformers'}<=previous.keys() or previous['capability']!=[12,0]:
        return None
    return 'fresh_blackwell_peer' if dict(previous,name=current['name'])==current else None


def archived_differences(old,fresh):
    """Check the full historical singleton identity and outputs except timing and numeric logprobs.

    >>> old=dict(tokens=[3],sampler_logprobs=[-0.1],finish_reason='eos',nullable=None)
    >>> archived_differences(old,dict(old,sampler_logprobs=[-0.100001]))
    []
    >>> archived_differences(old,dict(old,tokens=[4],finish_reason='balanced'))
    ['finish_reason', 'tokens']
    >>> archived_differences(old,{k:v for k,v in old.items() if k!='nullable'})
    ['nullable']
    """
    ignore={'generation_seconds','sampler_logprobs'}
    return _different(old,fresh,ignore)


def _different(old,new,ignore):
    return sorted(k for k in (set(old)|set(new))-ignore if k not in old or k not in new or old[k]!=new[k])


def compare_rows(baseline,candidate):
    """All native fields, including every selected-token logprob, must match.

    Only wall time, the explicit physical accounting fields, and the truthful
    independent sampler label for a fully shared sibling are execution details.
    """
    ignore={'generation_seconds','prefix_fork','prefix_fork_role'}
    if candidate['prefix_fork_role']=='sibling' and candidate['prefix_fork']['full_trajectory_shared']:
        if candidate['seed_semantics']!='independent_per_draw_torch_generator':
            raise ValueError('Unidentified independent sibling RNG')
        ignore.add('seed_semantics')
    return _different(baseline,candidate,ignore)


def benchmark(bundle,run,bindings,baseline_dir,out,fresh_baseline=False):
    import torch
    from sr_rule_mechanism.runtime.scorer import score_response
    from sr_rule_mechanism.runtime.training import validate_raw
    from sr_rule_mechanism.runtime.training_backend import Engine
    from .eval_batch import device_identity,source_sha as dispatch_sha

    bundle,run,bindings,baseline_dir,out=(Path(p).resolve() for p in (bundle,run,bindings,baseline_dir,out))
    if any(out.is_relative_to(p) for p in (run,bundle,baseline_dir)):
        raise ValueError('Technical output must be a new directory outside the immutable inputs')
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status='IN_PROGRESS',schema=eval_exact.SCHEMA,batch_size=2,source_sha256=eval_exact.source_sha(),
                benchmark_sha256=sha(Path(__file__)),dispatch_sha256=dispatch_sha(),design_sha256=sha(run/'DESIGN_FREEZE.json'),
                bindings_sha256=sha(bindings),device=device_identity(torch),slurm_job=os.getenv('SLURM_JOB_ID'),
                formal_requests_written=0,prior_receipt_sha256=sha(baseline_dir/'result.json'),
                baseline_timing_scope='fresh matched singleton' if fresh_baseline else 'archived same-device full singleton timing')
    write(out/'STATUS.json',report)
    try:
        previous=json.loads((baseline_dir/'result.json').read_text())
        mode=device_mode(previous['device'],report['device'],fresh_baseline)
        if (previous['batch_size']!=2 or mode is None
            or any(previous[k]!=report[k] for k in ('design_sha256','bindings_sha256'))):
            raise ValueError('First-stage baseline belongs to another campaign or numerical environment')
        report.update(device_comparison_mode=mode,archived_device=previous['device'],
                      measured_device_total_bytes=int(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory))
        design=run/'evaluation/freeze'
        inputs={(r['root_id'],r['view']):r['materialized'] for r in rows(design/'cases.jsonl')}
        reqs={r['request_key']:r for r in rows(design/'requests.jsonl')}
        if sha(design/'cases.jsonl')!=previous['inputs_sha256']:
            raise ValueError('Frozen inputs changed')
        # Match the native technical run label embedded in every original RAW.
        engine=Engine(bundle,bindings,previous['parent'],out,2026120791,'EVAL_BATCH_TECHNICAL')
        report.update(parent=previous['parent'],policy_sha256=engine.backend.policy_sha256,
                      inputs_sha256=sha(design/'cases.jsonl'))
        if previous['policy_sha256']!=engine.backend.policy_sha256:
            raise ValueError('Different policy from first-stage baseline')
        groups=[]
        for g in previous['groups']:
            task,panel,view,rid=(g[k] for k in ('task','panel','view','root_id'))
            item=inputs[rid,view]
            public={k:item[k] for k in ('prompt','assistant_prefill','image_file','image_sha256')}
            prefix=f'{task}-{panel}-{view}'
            archive=baseline_dir/(prefix+'-baseline.json')
            baseline=json.loads(archive.read_text())
            pairs=[(row['request_id'],row['seed']) for row in baseline]
            expected=[]
            for d in range(2):
                key=f'{rid}/{view}/d{d:02d}'
                expected.append(('BENCH/'+key,reqs[key]['seed']))
            if pairs!=expected or len(baseline)!=2:
                raise ValueError('Baseline request/seed mismatch '+prefix)
            engine.prepare(public,design)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.monotonic()
            candidate=eval_exact.sample_pair(engine,public,design,pairs)
            torch.cuda.synchronize()
            seconds=time.monotonic()-start
            peak=torch.cuda.max_memory_allocated()
            write(out/(prefix+'-candidate.json'),candidate)
            baseline_seconds=g['baseline_seconds']
            raw_ref=[str(archive)]
            if fresh_baseline:
                torch.cuda.synchronize()
                start=time.monotonic()
                fresh=[engine.sample(dict(public,request_id=key),design,seed) for key,seed in pairs]
                torch.cuda.synchronize()
                baseline_seconds=time.monotonic()-start
                f=out/(prefix+'-fresh-baseline.json')
                write(f,fresh)
                raw_ref.append(str(f))
            checks=[]
            for i,(old,new) in enumerate(zip(baseline,candidate,strict=True)):
                validate_raw(old);validate_raw(new)
                local=fresh[i] if fresh_baseline else old
                validate_raw(local)
                fields=compare_rows(local,new)
                archive_fields=archived_differences(old,local)
                archive_logprobs_equal=old['sampler_logprobs']==local['sampler_logprobs']
                if mode=='same_device' and not archive_logprobs_equal:
                    archive_fields.append('sampler_logprobs')
                score=lambda r:score_response(r['full_text'],item['private_case'],finish_reason=r['finish_reason'],bundle=bundle)
                same_score=score(old)==score(local)==score(new)
                checks.append(dict(request_id=old['request_id'],different_native_fields=fields,
                                   archived_different_fields=archive_fields,archived_logprobs_equal=archive_logprobs_equal,
                                   tokens=old['completion_token_count'],finish=old['finish_reason'],score_equal=same_score,
                                   bit_exact_logprobs=local['sampler_logprobs']==new['sampler_logprobs'],
                                   passed=not fields and not archive_fields and same_score))
            groups.append(dict(task=task,panel=panel,view=view,root_id=rid,checks=checks,
                               baseline_seconds=baseline_seconds,candidate_seconds=seconds,peak_bytes=peak,
                               saved_baseline_sha256=sha(archive),baseline_raw=raw_ref,accounting=candidate[0]['prefix_fork']))
            write(out/'STATUS.json',dict(report,completed_groups=groups))
        if len(groups)!=4 or sum(len(g['checks']) for g in groups)!=8 or {g['task']+'/'+g['view'] for g in groups}!={'A_TIES/selected_first_chart','A_TIES/selected_first_list',
                'B_VALUES/chart_beta_chart','B_VALUES/chart_beta_report'}:
            raise ValueError('First-stage coverage is incomplete')
        base=sum(g['baseline_seconds'] for g in groups)
        actual=sum(g['candidate_seconds'] for g in groups)
        exact=all(c['passed'] for g in groups for c in g['checks'])
        forked=any(g['accounting']['cache_snapshots'] and g['accounting']['sibling_native_forwards']>0 for g in groups)
        shared=any(g['accounting']['full_trajectory_shared'] for g in groups)
        report.update(status='PASS' if exact and forked and shared and base>actual else 'FALLBACK',
                      all_bit_exact=exact,tested_divergence=forked,tested_complete_sharing=shared,
                      speedup=base/actual,timings=dict(candidate_seconds=actual,baseline_seconds=base),groups=groups)
    except BaseException as exc:
        report.update(status='FALLBACK',error=f'{type(exc).__name__}: {exc}',speedup=None,timings=None)
        write(out/'result.json',report)
        write(out/'STATUS.json',report)
        raise
    write(out/'result.json',report)
    write(out/'STATUS.json',report)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('bundle','run','bindings','baseline-dir','out'):
        p.add_argument('--'+key,required=True,type=Path)
    p.add_argument('--fresh-baseline',action='store_true',help='Retime the four singleton pairs on this allocation')
    result=benchmark(**vars(p.parse_args()))
    print(json.dumps(result))
    sys.exit(0 if result['status']=='PASS' else 2)
