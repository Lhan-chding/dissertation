"""Run the requested A/Bs once at a two-GPU task boundary, prior to model loading."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from sr_rule_mechanism.runtime.queue import write_json


HERE = Path(__file__).resolve().parent
SOURCES = ('eval_batch.py', 'eval_benchmark.py', 'probe.py', 'probe_benchmark.py',
           'train.py', 'train_benchmark.py', 'bench_alloc.py')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def arm(run):
    run = run.resolve()
    request = dict(design_sha256=digest(run/'DESIGN_FREEZE.json'), bench_alloc_sha256=digest(Path(__file__)),
                   sources={name: digest(HERE/name) for name in SOURCES})
    write_json(run/'speed/BENCHMARK_REQUEST.json', request)


def maybe_benchmark(run):
    run = Path(run).resolve()
    directory = run/'speed'
    request_path = directory/'BENCHMARK_REQUEST.json'
    if not request_path.is_file():
        return
    job = os.environ.get('SLURM_JOB_ID', '')
    gpus = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if not job.isdecimal() or len(gpus) != 2 or len(set(gpus)) != 2 or not all(gpus):
        return
    end = os.environ.get('SLURM_JOB_END_TIME')
    if end and int(end)-time.time() < 3600:
        return
    with (directory/'benchmark.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if not request_path.is_file():
            return
        request = json.loads(request_path.read_text())
        if (request['design_sha256'] != digest(run/'DESIGN_FREEZE.json') or
                request['sources'] != {name: digest(HERE/name) for name in SOURCES}):
            print('Skipped obsolete speed benchmark request', flush=True)
            return
        run_benchmarks(run, directory, request, job, gpus)


def run_benchmarks(run, directory, request, job, gpus):
    root = run.parent/'speed_validation'/f'{job}-{time.time_ns()}'
    root.mkdir(parents=True)
    freeze = json.loads((run/'DESIGN_FREEZE.json').read_text())
    shared = ['--run', str(run), '--bundle', freeze['bundle'], '--bindings', str(run/'resolved_bindings.json')]
    receipt = {'eval': root/'eval/result.json', 'eval4': root/'eval4/result.json',
               'probe': root/'probe.json', 'train': root/'train.json'}
    commands = {
        'eval': ['eval_benchmark', *shared, '--out', str(root/'eval'), '--batch-size', '2'],
        'eval4': ['eval_benchmark', *shared, '--out', str(root/'eval4'), '--batch-size', '4'],
        'probe': ['probe_benchmark', *shared, '--out', str(receipt['probe'])],
        'train': ['train_benchmark', '--run', str(run), '--cell', 'A_TIES/b0/r1/ALIGN',
                  '--out', str(receipt['train'])]}
    state = dict(job=job, directory=str(root), design_sha256=request['design_sha256'], results={})

    def one(kind, devices):
        module, *args = commands[kind]
        with (root/(kind+'.log')).open('wb') as log:
            child = subprocess.run([sys.executable, '-m', 'sr_rule_speed.'+module, *args],
                                   cwd=run.parent, stdout=log, stderr=subprocess.STDOUT,
                                   env={**os.environ, 'CUDA_VISIBLE_DEVICES': ','.join(devices)})
        path = receipt[kind]
        if not path.is_file():
            return dict(status='ERROR', returncode=child.returncode, log=str(root/(kind+'.log')))
        value = json.loads(path.read_text())
        return dict(status=value.get('status') if not child.returncode or value.get('status')=='FALLBACK'
                    else 'ERROR', returncode=child.returncode, speedup=value.get('speedup'),
                    receipt=str(path), sha256=digest(path))

    def publish(kind, result):
        state['results'][kind] = result
        if result['status'] == 'PASS':
            target = directory/'ACTIVATION.json'
            value = json.loads(target.read_text()) if target.is_file() else dict(
                design_sha256=state['design_sha256'], features={})
            if value['design_sha256'] != state['design_sha256']:
                raise ValueError('Different design in activation marker')
            value['features'][kind] = {k: result[k] for k in ('receipt','sha256')}
            write_json(target,value)
        write_json(directory/'BENCHMARK_STATUS.json',state)

    write_json(directory/'BENCHMARK_STATUS.json',state)
    with ThreadPoolExecutor(max_workers=2) as pool:
        probe = pool.submit(one, 'probe', [gpus[1]])
        pair = one('eval', [gpus[0]])
        publish('eval', pair)
        if pair['status'] == 'PASS':
            wide = one('eval4', [gpus[0]])
            state['eval_width_four'] = wide
            if wide['status'] == 'PASS':
                from .eval_batch import combine_receipts
                result = root/'eval_combined.json'
                combine_receipts(receipt['eval'], receipt['eval4'], result)
                publish('eval', dict(status='PASS', receipt=str(result),
                                     sha256=digest(result), speedup=json.loads(result.read_text())['speedup']))
        publish('probe', probe.result())
    publish('train', one('train', gpus))
    (directory/'BENCHMARK_REQUEST.json').unlink()
    print('Speed benchmarks completed:', state, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('arm','run'))
    parser.add_argument('--run', type=Path, required=True)
    options = parser.parse_args()
    (arm if options.action=='arm' else maybe_benchmark)(options.run)
