"""Materialize the three independent frozen world sets and their request identities."""
import argparse
import json
from pathlib import Path
from . import data, evaluation_panels, probe_cases
from .queue import write_json


def prepare(bundle, run):
    train = data.freeze_training(bundle, run)
    used = set(data.historical_world_keys(bundle))
    train_keys = {json.loads(line)['unlabeled_world_query_key'] for line in Path(train['worlds']).open()}
    if used & train_keys:
        raise ValueError('A registered training world overlaps the historical panel')
    used.update(train_keys)
    evaluation = run / 'evaluation/freeze'
    eval_report = evaluation_panels.freeze(bundle, evaluation, excluded_world_keys=used)
    used.update(json.loads(line) for line in (evaluation / 'world_keys.jsonl').open())
    probe = probe_cases.freeze_probe_panel(bundle, run, occupied_keys=used)
    result = dict(training_manifest=train, evaluation_manifest=eval_report, probe_manifest=probe)
    write_json(run / 'panels.json', result, freeze=True)
    print('Prepared', train['counts'], eval_report['counts'], probe['sha256'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', required=True, type=Path)
    parser.add_argument('--run', required=True, type=Path)
    args = parser.parse_args()
    prepare(args.bundle.resolve(), args.run.resolve())
