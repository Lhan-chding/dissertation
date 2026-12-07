"""Measure exact evaluation prefix sharing once on a free task-boundary GPU."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from sr_rule_mechanism.runtime.queue import write_json
from .bench_alloc import HERE, digest


FILES = ('exact_alloc.py','eval_exact.py','eval_exact_benchmark.py','eval_batch.py','eval_benchmark.py')


def arm(run):
    state = json.loads((run/'speed/BENCHMARK_STATUS.json').read_text())
    main = Path(state['results']['eval']['receipt'])
    if main.parent.parent != Path(state['directory']) or digest(main) != state['results']['eval']['sha256']:
        raise ValueError('First evaluation benchmark does not match its result')
    files = [main, *sorted(main.parent.glob('*-baseline.json'))]
    if len(files) != 5:
        raise ValueError('Expected four paired single-draw baselines')
    request = dict(exact_alloc_sha256=digest(Path(__file__)), design_sha256=digest(run/'DESIGN_FREEZE.json'),
                   sources={f:digest(HERE/f) for f in FILES}, baselines={str(f):digest(f) for f in files},
                   baseline_dir=str(main.parent))
    write_json(run/'speed/EXACT_REQUEST.json',request)


def maybe_exact(run):
    run = Path(run).resolve()
    speed = run/'speed'
    path = speed/'EXACT_REQUEST.json'
    devices = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    if not path.is_file() or not devices[0] or not os.environ.get('SLURM_JOB_ID','').isdecimal():
        return
    with (speed/'exact.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if not path.is_file():
            return
        req = json.loads(path.read_text())
        if (req['design_sha256'] != digest(run/'DESIGN_FREEZE.json') or
            req['sources'] != {f:digest(HERE/f) for f in FILES} or
            any(digest(Path(f))!=v for f,v in req['baselines'].items())):
            raise ValueError('Exact benchmark inputs or sources changed')
        status = speed/'EXACT_STATUS.json'
        result = json.loads(status.read_text()) if status.is_file() else {}
        if result.get('request_sha256') != digest(path) or 'status' not in result:
            end = os.environ.get('SLURM_JOB_END_TIME')
            if end and int(end)-time.time()<360:
                return
            dest = run.parent/'speed_validation'/('exact-'+str(time.time_ns()))
            log = dest.with_suffix('.log')
            freeze = json.loads((run/'DESIGN_FREEZE.json').read_text())
            cmd = [sys.executable,'-m','sr_rule_speed.eval_exact_benchmark','--run',str(run),
                   '--bundle',freeze['bundle'],'--bindings',str(run/'resolved_bindings.json'),
                   '--baseline-dir',req['baseline_dir'],'--out',str(dest),'--fresh-baseline']
            common = dict(request_sha256=digest(path),job=os.environ['SLURM_JOB_ID'],log=str(log))
            write_json(status,common)
            with log.open('wb') as out:
                rc=subprocess.run(cmd,cwd=run.parent,stdout=out,stderr=subprocess.STDOUT,
                                  env={**os.environ,'CUDA_VISIBLE_DEVICES':devices[0]}).returncode
            p=dest/'result.json'
            receipt=json.loads(p.read_text()) if p.is_file() else {}
            result=dict(common,status=receipt.get('status','ERROR'),returncode=rc,receipt=str(p),
                        speedup=receipt.get('speedup'),sha256=digest(p) if p.is_file() else None)
            if result['status']=='PASS' and rc:
                result['status']='ERROR'
            write_json(status,result)
        if result['status']=='PASS':
            # The original two-card comparison owns this lock until its last publication.
            # A later task can publish the completed exact result without repeating any draws.
            with (speed/'benchmark.lock').open('a') as shared:
                try:
                    fcntl.flock(shared,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:
                    return
                marker=speed/'ACTIVATION.json'
                policy=json.loads(marker.read_text()) if marker.exists() else dict(
                    design_sha256=req['design_sha256'],features={})
                if policy['design_sha256']!=req['design_sha256']:
                    raise ValueError('Activation belongs to another design')
                policy['features']['eval']={k:result[k] for k in ('receipt','sha256')}
                write_json(marker,policy)
        path.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('arm','run'))
    p.add_argument('--run',type=Path,required=True)
    args=p.parse_args()
    (arm if args.action=='arm' else maybe_exact)(args.run.resolve())
