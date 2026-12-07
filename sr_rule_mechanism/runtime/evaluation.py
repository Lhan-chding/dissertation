"""Schedule and execute immutable evaluation endpoints with per-request restart."""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .evaluation_panels import TASKS, encode, freeze, sha


def read_rows(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def queue_entries(bundle,run,bindings):
    """One writer/endpoint. Chunks within a path depend only on its checkpoint."""
    bundle, run, bindings = map(lambda x:Path(x).resolve(), (bundle, run, bindings))
    matrix = json.loads((bundle/'config/run_matrix.json').read_text())
    endpoints = [dict(task=t,parent=p,arm='START',replicate=0,step=0)
                 for t in TASKS for p in ('b0','b1')]
    endpoints.extend(dict(item,step=step) for item in matrix for step in (2,8,16,24))
    entries = []
    for ep in endpoints:
        task,parent,arm,rep,step = (ep[k] for k in ('task','parent','arm','replicate','step'))
        cell = f'{task}/{parent}/r{rep}/{arm}'
        job = f'{cell}/{step:02d}'
        deps = [] if not step else [f'train/{job}']
        entries.append(dict(id='evaluate/'+job,deps=deps, gpus=1,
            argv=[sys.executable,'-m','sr_rule_mechanism.runtime.evaluation','run','--bundle',str(bundle),
                  '--run',str(run),'--bindings',str(bindings),'--task',task,'--parent',parent,
                  '--arm',arm,'--replicate',str(rep),'--step',str(step)],
            receipt=str(run/'evaluation'/job/'RECEIPT.json')))
    return entries


def request_subset(design, task, step, arm):
    transfer = set(json.loads((design/'transfer_roots.json').read_text()))
    for req in read_rows(design/'requests.jsonl'):
        if req['task']==task:
            if req['panel']=='CALIB' and step!=0:
                continue
            if (req['panel']=='DEV') != (step not in (0,24)):
                continue
            yield req
        elif (step==24 and arm in ('C100','M50','MZERO_L') and req['panel']=='AUTH_MAIN'
              and req['root_id'] in transfer and req['draw']<2):
            # Same held-out input/draw/seed, evaluated under the other policy.
            yield dict(req,panel='TRANSFER')


def _durable_rows(folder, identity, allowed):
    seen = set()
    for file in sorted(folder.glob('attempt-*.jsonl')):
        with file.open('rb') as stream:
            for line in stream:
                if not line.endswith(b'\n'):
                    # Preserve interrupted fragments in their source attempt.
                    break
                row = json.loads(line)
                key = row['request']['request_key']
                if (key in seen or key not in allowed or row['endpoint']!=identity
                    or row['request']!=allowed[key]):
                    raise ValueError(f'Conflicting durable evaluation record {key}')
                seen.add(key)
    return seen


def _atomic_json(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(encode(obj)+'\n')
    os.replace(tmp,path)


def execute(bundle,run,bindings_path,task,parent,arm,replicate,step):
    from . import scorer
    from .training_backend import Engine
    from .training import validate_raw
    bundle,run,bindings_path = map(Path,(bundle,run,bindings_path))
    matrix = json.loads((bundle/'config/run_matrix.json').read_text())
    cell = f'{task}/{parent}/r{replicate}/{arm}'
    valid = any((x['task'],x['parent'],x['arm'],x['replicate'])==(task,parent,arm,replicate) for x in matrix)
    if not ((step in (2,8,16,24) and valid) or
            (step==0 and task in TASKS and parent in ('b0','b1') and arm=='START' and replicate==0)):
        raise ValueError('Unregistered evaluation endpoint')
    design = run/'evaluation/freeze'
    receipt = json.loads((design/'FREEZE.json').read_text())
    for name,digest in receipt['files'].items():
        if sha(design/name)!=digest:
            raise ValueError('Evaluation inputs changed: '+name)
    requests = {r['request_key']:r for r in request_subset(design,task,step,arm)}
    count = (4352 if task=='A_TIES' else 4096) if step in (24,0) else 64
    if step==0 and task=='B_VALUES':
        count+=64
    if step==24 and arm in ('C100','M50','MZERO_L'):
        count+=256
    if len(requests)!=count:
        raise ValueError('Unexpected evaluation request count')
    cases = {(r['root_id'],r['view']):r['materialized'] for r in read_rows(design/'cases.jsonl')}
    path = run/'evaluation'/cell/f'{step:02d}'
    path.mkdir(parents=True,exist_ok=True)
    bind=json.loads(bindings_path.read_text())
    checkpoint=None
    if step:
        ckpt=run/'paths'/cell/f'step-{step:03d}'
        marker=json.loads((ckpt/'COMMIT.json').read_text())
        checkpoint=ckpt/'state.pt'
        if sha(checkpoint)!=marker['state_sha256']:
            raise ValueError('Trained evaluation checkpoint changed')
        if marker['step']!=step or any(marker['identity'][k]!=v for k,v in
                dict(task=task,parent=parent,arm=arm,replicate=replicate).items()):
            raise ValueError('Checkpoint belongs to another evaluation path')
        state_identity=marker['state_sha256']
    else:
        state_identity=sha(bindings_path)
    identity=dict(task=task,parent=parent,replicate=replicate,arm=arm,step=step,
                  state_binding=state_identity,design_sha256=sha(design/'FREEZE.json'))
    seen=_durable_rows(path,identity,requests)
    if len(seen)!=count:
        engine=Engine(bundle,bind,parent,path,2026120791,'EVAL/'+cell+f'/{step}')
        if checkpoint:
            import torch
            state=torch.load(checkpoint,map_location='cpu',weights_only=True)
            engine.load_policy(state['policy'])
            engine.runtime.identity.update(step=step,arm=arm)
            del state
        expected_policy=marker['policy_sha256'] if step else bind['starts'][parent]['policy_sha256']
        if engine.backend.policy_sha256!=expected_policy:
            raise ValueError('Selected evaluation policy identity differs')
        attempt=path/f'attempt-{time.time_ns()}.jsonl'
        with attempt.open('x') as output:
            for key,req in requests.items():
                if key in seen:
                    continue
                item=cases[req['root_id'],req['view']]
                public={k:item[k] for k in ('prompt','assistant_prefill','image_file','image_sha256')}
                raw=engine.sample(dict(public,request_id='EVAL/'+cell+f'/{step:02d}/'+key),design,req['seed'])
                validate_raw(raw)
                if raw['policy_sha256']!=expected_policy:
                    raise ValueError('Evaluation policy identity changed during sampling')
                measures=scorer.score_response(raw['full_text'],item['private_case'],raw['finish_reason'],bundle=bundle)
                output.write(encode(dict(endpoint=identity,request=req,raw=raw,score=measures))+'\n')
                output.flush()
                os.fsync(output.fileno())
                seen.add(key)
    result=dict(endpoint=identity,count=len(seen),
                attempts={p.name:sha(p) for p in sorted(path.glob('attempt-*.jsonl'))})
    _atomic_json(path/'RECEIPT.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_subparsers(dest='operation',required=True)
    prepare=actions.add_parser('freeze')
    prepare.add_argument('--bundle',required=True,type=Path)
    prepare.add_argument('--out',required=True,type=Path)
    prepare.add_argument('--font',type=Path)
    prepare.add_argument('--exclude',action='append',default=[],type=Path,help='JSONL of canonical unlabeled world keys')
    launch=actions.add_parser('run')
    for key in ('bundle','run','bindings'):
        launch.add_argument('--'+key,type=Path,required=True)
    for key in ('task','arm','parent'):
        launch.add_argument('--'+key,required=True)
    for key in ('replicate','step'):
        launch.add_argument('--'+key,type=int,required=True)
    args=parser.parse_args()
    if args.operation=='freeze':
        keys={r for p in args.exclude for r in read_rows(p)}
        result=freeze(args.bundle,args.out,excluded_world_keys=keys,font=args.font)
    else:
        result=execute(args.bundle,args.run,args.bindings,args.task,args.parent,args.arm,args.replicate,args.step)
    print(encode(result))


if __name__=='__main__':
    from .campaign import speed_runtime
    speed_runtime().launch('eval')
