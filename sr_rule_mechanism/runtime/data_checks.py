"""Check archived J equivalence and the new oracle/renderer boundary without a GPU."""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

from . import data, scorer


def reference_answer(case):
    task = case['task']
    values = task['world']['series']
    names = task['world']['categories']
    gold = case['gold']
    return dict(evidence=[dict(series=s,category=c,value=v) for s,vs in values.items()
                          for c,v in zip(names,vs)],
                selected=gold['selected'], bindings=[dict(category=c,operand=v) for c,v in gold['bindings'].items()],
                aggregate=task['query']['aggregate'], answer=gold['answer'])


def run(bundle):
    data.modules(bundle)
    cases = {r['case_id']:r for r in map(json.loads,(bundle/'reference/e1_assets/private_cases.jsonl').read_text().splitlines())}
    count = witnesses = 0
    for path in sorted(bundle.glob('reference/e1_raw/*/*/RAW.jsonl')):
        with path.open() as raw:
            for row in map(json.loads,raw):
                result = scorer.score_response(row['full_text'],cases[row['case_id']],row['finish_reason'])
                if row['J'] != result['J']:
                    raise ValueError('chart reward regression: '+row['request_id'])
                witnesses += int(result['J'] and (result['S']==0 or result['B']==0))
                count += 1
    witness = json.loads(Path(__file__).with_name('data_chart_witness.json').read_text())
    observed = scorer.score_response(witness['full_text'],witness['case'],witness['finish_reason'])
    if count != 512 or {k:observed[k] for k in ('J','S','B')} != witness['source_score']:
        raise ValueError('archived replay count or archived J/S/B witness differs')
    slot = dict(root_id='CPU_DATA_BOUNDARY', slot=3, world_seed=7, permutation_seed=18, structure='3_choose_2',
                direction='largest', aggregate='mean', planned_conflict=True)
    for n, st in ((8,'3_choose_2'),(8,'4_choose_1'),(8,'4_choose_3'),(10,'2_choose_1')):
        chart, alt = [data.build_a_case(bundle,dict(slot,structure=st),n=n,authority=a) for a in ('chart','list')]
        for target, wrong in ((chart,alt),(alt,chart)):
            def score(obj,finish='balanced'):
                return scorer.score_response(json.dumps(obj), target, finish)
            valid = reference_answer(target)
            correct = score(valid)
            if (correct['S'],correct['B'],correct['J'],correct['A']) != (1,1,1,1):
                raise ValueError('correct A response rejected')
            if score(dict(valid,answer=wrong['gold']['answer']))['J']:
                raise ValueError('wrong authorized answer accepted')
            if score(dict(valid,evidence=valid['evidence'][1:]))['J']:
                raise ValueError('missing Alpha cell accepted')
            if score(dict(valid,evidence=[dict(valid['evidence'][0],value=11),*valid['evidence'][1:]]))['J']:
                raise ValueError('false certificate accepted')
            eos = score(valid,'eos')
            if eos['J_train'] != 0 or eos['J_eval'] != 1:
                raise ValueError('EOS reward contract')
        for malformed in ('{} trailing','{"answer":1,"answer":2}','{"answer":NaN}'):
            bad = scorer.score_response(malformed,chart)
            if bad['J'] or bad['c_known']:
                raise ValueError('malformed answer treated as semantic observation')
    with tempfile.TemporaryDirectory() as temp:
        for name,alternate in (('A_TIES','list'),('B_VALUES','report')):
            m50 = data.training_groups(bundle,temp,name,'b0',1,'M50',1)
            zero = data.training_groups(bundle,temp,name,'b0',1,'MZERO_L',1)
            if sum(g['authority']==alternate for g in m50) != 8 or sum(g['planned_conflict'] for g in m50) != 12:
                raise ValueError('unbalanced first-step assignment')
            for left,right in zip(m50,zero,strict=True):
                if any(left[k]!=right[k] for k in ('input_id','case_id','group_seed','draw_seeds','image_sha256')):
                    raise ValueError('MZERO_L training input differs from M50')
                if name=='B_VALUES':
                    task=left['private_case']['task']
                    obj=data.modules(bundle).b.oracle_response(task)
                    s=scorer.score_response(json.dumps(obj),left['private_case'])
                    if (s['J'],s['S'],s['B'],s['A']) != (1,1,1,1):
                        raise ValueError('B score/route mismatch')
    return dict(historical_rows=count, archived_J_mismatches=0, historical_step1_J1_incorrect_S_or_B=witnesses,
                archived_J1_S0_B0_witness=witness['request_id'],
                authorized_TIES_structures_checked=4, paired_training_steps_checked=2)


def verify_archive(delivery):
    cases = {r['case_id']:r for r in map(json.loads,(delivery/'evidence/cluster/private_cases.jsonl').open())}
    ids = set()
    witnesses = 0
    for path in sorted((delivery/'phases/remote').glob('**/audit/steps/step-*/RAW.jsonl')):
        with path.open() as stream:
            for row in map(json.loads,stream):
                request = row['request_id']
                if request in ids:
                    raise ValueError('duplicate archived training request: '+request)
                ids.add(request)
                result = scorer.score_response(row['full_text'],cases[row['case_id']],row['finish_reason'])
                if result['J'] != row['J']:
                    raise ValueError('archived native J mismatch: '+request)
                witnesses += int(result['J'] and (result['S']==0 or result['B']==0))
    if len(ids) != 12288:
        raise ValueError('archived training replay incomplete')
    return dict(historical_unique_train_rows=len(ids),historical_J_mismatches=0,
                historical_J1_incorrect_S_or_B=witnesses)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('bundle',type=Path)
    parser.add_argument('--archived-delivery',type=Path)
    args = parser.parse_args()
    result = run(args.bundle)
    if args.archived_delivery:
        result.update(verify_archive(args.archived_delivery))
    print(json.dumps(result,sort_keys=True))
