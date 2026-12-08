"""Freeze the materialized campaign, launch independent slots, and publish its CPU result."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from . import evaluation, probes, queue
from .registration import sha

QOS = 'soujanya-poria-startfund-2026-03'
CODE = Path(__file__).resolve().parents[1]


def source_files():
    return {str(p.relative_to(CODE)): sha(p) for p in sorted(CODE.rglob('*'))
            if p.suffix in {'.py','.sh','.json'} and not p.name.startswith('.')}


def speed_runtime():
    file = CODE.parent / 'sr_rule_speed/activation.py'
    if sha(file) != '82c28b6d93f1575abaf3f315fac2bdd1c3f872276dd6dc9a16b4fa2e5381cd2b':
        raise ValueError('Speed dispatcher differs from its registered implementation')
    from sr_rule_speed import activation
    if Path(activation.__file__).resolve() != file.resolve():
        raise ValueError('Unexpected speed dispatcher location')
    return activation


def prepare(bundle, run):
    from . import data
    panels = json.loads((run / 'panels.json').read_text())
    bindings = run / 'resolved_bindings.json'
    selected = json.loads(bindings.read_text())
    sources = source_files()
    historical = data.verify_historical_training(bundle, run)
    history_keys = data.historical_world_keys(bundle)
    eval_keys = set(json.loads(line) for line in (run/'evaluation/freeze/world_keys.jsonl').open())
    probe_keys = {json.loads(line)['unlabeled_world_query_key'] for line in Path(panels['probe_manifest']['path']).open()}
    if eval_keys & history_keys or probe_keys & history_keys or eval_keys & probe_keys:
        raise ValueError('Independent world sets overlap')
    extras = probes.queue_entries(bundle, run, bindings)
    extras.extend(evaluation.queue_entries(bundle, run, bindings))
    plan = queue.build_plan(run, bundle, bindings, extras)
    write = queue.write_json
    write(run/'IMPLEMENTED_ENTRYPOINTS.json', dict(training='sr_rule_mechanism.runtime.training',
          mechanism='sr_rule_mechanism.runtime.probes', evaluation='sr_rule_mechanism.runtime.evaluation',
          delivery='sr_rule_mechanism.runtime.delivery', queue='sr_rule_mechanism.runtime.queue'), freeze=True)
    freeze = dict(experiment_id=selected['experiment_id'], bundle=str(bundle),
        bundle_manifest_sha256=sha(bundle/'MANIFEST_SHA256.json'),
        scientific_config_sha256=sha(bundle/'config/experiment.json'), bindings_sha256=sha(bindings),
        start_mode=selected['start_mode'], e1_anchor_mode=selected['e1_anchor_mode'],
        queue_sha256=sha(plan), sources=sources, archived_exclusions=historical,
        resource_profile='dual_GPU_lossless_saved_tensor_FP32', **panels)
    write(run/'DESIGN_FREEZE.json', freeze, freeze=True)
    return freeze


def check(run):
    freeze = json.loads((run/'DESIGN_FREEZE.json').read_text())
    if not speed_runtime().verified_sources(CODE, freeze['sources'], source_files()) or sha(run/'resolved_bindings.json') != freeze['bindings_sha256']:
        raise ValueError('Worker code or assets differ from freeze')
    if sha(run/'queue/plan.json') != freeze['queue_sha256']:
        raise ValueError('Queue differs from frozen design')
    slot = os.environ['SLURM_JOB_NAME'].rsplit('-', 1)[-1]
    if slot not in ('0','1'):
        raise ValueError('Expected one of the two registered GPU slots')
    parent = 'b' + slot
    directory = run / 'canary' / parent
    receipt = directory / 'PASS.json'
    if not receipt.exists():
        subprocess.run([sys.executable, '-m', 'sr_rule_mechanism.runtime.backend_canary',
                        '--bundle', freeze['bundle'], '--bindings', str(run/'resolved_bindings.json'),
                        '--parent', parent, '--output', str(directory)], check=True)
    result = json.loads(receipt.read_text())
    if (result['status'] != 'PASS' or result['full_length_capacity_tokens'] != 1536
            or result['parent'] != parent or result['bindings_sha256'] != freeze['bindings_sha256']
            or result['backend_sha256'] != freeze['sources']['runtime/backend.py']
            or result['engine_sha256'] != freeze['sources']['runtime/training_backend.py']
            or result['source_sha256'] != freeze['sources']['runtime/backend_canary.py']):
        raise ValueError('GPU profile or parent does not match checked runtime')
    for name in ('technical_state.pt', 'technical_chart.png'):
        (directory/name).unlink(missing_ok=True)


def submit_delivery(run):
    q = run / 'queue'
    with queue.take_lock(q/'delivery.lock', blocking=True):
        receipt = q/'delivery_submission.json'
        if receipt.exists():
            return
        name = 'lhan-result-' + queue.key(str(run))[:10]
        active = subprocess.check_output(['squeue','--me','-h','--name',name,'-o','%i'], text=True).split()
        if len(active) > 1:
            raise ValueError('Multiple delivery jobs')
        freeze = json.loads((run/'DESIGN_FREEZE.json').read_text())
        job = active[0] if active else subprocess.check_output([
            'sbatch','--parsable','--job-name',name,'--partition=cluster02','--account=rose',
            '--qos',QOS,'--ntasks=1','--cpus-per-task=2','--mem=6G','--time=24:00:00',
            '--output',str(q/'logs/delivery-%j.log'),'--chdir',os.getcwd(),
            str(CODE/'slurm/deliver.sh'),sys.executable,freeze['bundle'],str(run)],text=True).strip()
        queue.write_json(receipt, dict(job=job, name=name))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    ready = actions.add_parser('prepare')
    ready.add_argument('--bundle', type=Path, required=True)
    ready.add_argument('--run', type=Path, required=True)
    checked = actions.add_parser('check')
    checked.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'check':
        check(args.run.resolve())
    else:
        run = args.run.resolve()
        prepare(args.bundle.resolve(), run)
        opts = argparse.Namespace(run=run, jobs=2, account='rose', partition='cluster02',
                                  qos=QOS, gres='gpu:pro6000:2', cpus=8, mem='66G', time='24:00:00')
        queue.submit(opts)
