"""Freeze outcome-independent evaluation inputs shared by all policy endpoints."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

NS = 'SRRM20261207'
TASKS = ('A_TIES', 'B_VALUES')


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def H(*parts):
    # config/dataset_blueprint.json binds tools/plan.py::H.
    return int(hashlib.sha256(encode(parts).encode()).hexdigest()[:16], 16) % (2**63 - 1)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def bundled(directory, name):
    directory = Path(directory).resolve()
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
    module = importlib.import_module(name)
    if Path(module.__file__).resolve() != directory / (name + '.py'):
        raise ValueError(f'Unexpected source of {name}')
    return module


def specs(bundle):
    cfg = json.loads((bundle / 'config/experiment.json').read_text())
    for task in TASKS:
        panels = dict(cfg['evaluation'][task])
        panels['DEV'] = dict(roots=32, draws=1, views=panels['AUTH_MAIN']['views'])
        if task == 'B_VALUES':
            panels['CALIB'] = panels['DEV']
        for panel, plan in panels.items():
            strata = cfg['tasks'][task]['strata']
            for i in range(plan['roots']):
                block, ix = divmod(i, 4)
                structure = strata[ix]
                n = 8
                direction = ('largest', 'smallest')[block % 2]
                ag = ('sum', 'mean')[(block // 2) % 2]
                stratum = structure
                if panel == 'RETENTION':
                    direction, ag = ('largest', 'smallest')[ix % 2], ('sum', 'mean')[ix // 2]
                    stratum = f'{direction}_{ag}'
                elif panel == 'OOD_STRUCTURE' and task == 'A_TIES':
                    if i < 32:
                        n = 10
                    else:
                        structure = ('4_choose_1', '4_choose_3')[ix % 2]
                    stratum = f'n{n}_{structure}'
                elif panel == 'OOD_STRUCTURE' and task == 'B_VALUES':
                    structure = ('k4_sum', 'k4_mean')[ix % 2]
                    stratum = structure
                if task == 'B_VALUES' and panel != 'RETENTION':
                    ag = structure.split('_')[1]
                rid = f'{NS}_{task}_{panel}_{i:03d}'
                yield dict(task=task, panel=panel, index=i, root_id=rid, stratum=stratum,
                           structure=structure, direction=direction, aggregate=ag, n=n,
                           template_index=(block // 4) % 4, delta_sign=(-1, 1)[block % 2],
                           planned_conflict=panel not in ('CONTROL', 'RETENTION'),
                           views=plan['views'], draws=plan['draws'])


def _legacy(bundle):
    return bundled(bundle/'reference/cluster_sources/locked_dependencies/legacy_files', 'data_design')


def _retention(bundle, spec):
    from . import data
    native = _legacy(bundle)
    rng = random.Random(spec['world_seed'])
    categories = rng.sample(native.NAMES, 8)
    world = dict(categories=categories, series={'Alpha': rng.sample(native.GRID, 8),
                                                'Beta': rng.sample(native.GRID, 8)}, domain=[10, 90])
    q = dict(family='TOPK', selection_series='Alpha', value='Beta', k=2+(spec['index']//4)%3,
             direction=spec['direction'], aggregate=spec['aggregate'])
    task = dict(root_id=spec['root_id'], qid=spec['root_id'], world=world, query=q,
                structure='no_ties', gold=native.oracle_sort(world, q), boundary=[], boundary_indices=[],
                boundary_categories=[], strictly_better=[], strictly_better_indices=[], n=8, r=0)
    if native.oracle_enumerate(world, q) != task['gold']:
        raise ValueError('Retention oracle mismatch')
    orders = dict(chart_order=categories, conflict_order=categories, placebo_order=categories)
    case = data.case_from_a_task(bundle, task, orders, order='no_list', authority='chart')
    # Retention uses the original chart-only prompt and original chart tie sentence.
    case['prompt'] = native.build_context(task, 'NO_LIST', 'R', 0)['prompt']
    return {'chart_no_ties': case}


def view_authority(view):
    if view == 'no_list':
        return 'chart'
    return view.split('_')[-1] if view.split('_')[-1] in ('list','report') else 'chart'


def _cases(bundle, slot):
    from . import data
    task, panel = slot['task'], slot['panel']
    if panel == 'RETENTION':
        return _retention(bundle, slot)
    if task == 'A_TIES':
        base = data.build_a_case(bundle, slot, order='conflict' if slot['planned_conflict'] else 'chart',
                                 authority='chart', n=slot['n'])
        swaps = _legacy(bundle).swap_four(base['task'], slot['permutation_seed']) if panel=='SWAPS' else None
    else:
        base = data.build_b_case(bundle, slot, authority='chart')
        if panel == 'SWAPS':
            cf = bundled(bundle/'tools/task_b', 'counterfactuals')
            swaps, _ = cf.build_counterfactual_views({'task':base['task']}, slot['permutation_seed'])
            return {name:data.case_from_b_task(bundle, item['task']) for name,item in swaps.items()}
    result = {}
    for view in slot['views']:
        authority = view_authority(view)
        wording = slot['template_index'] if view.startswith('novel_') else None
        if task == 'A_TIES':
            root, orders = base['task'], base['orders']
            protocol = view.rsplit('_',1)[0] if panel=='PROTOCOL' else None
            order = {'no_list':'no_list','aligned':'chart'}.get(view,'conflict')
            if panel == 'SWAPS':
                graph, listed = int(view[1]), int(view[3])
                ctx = swaps[f'G{graph}_L{listed}']
                root = ctx['task']
                orders = dict(chart_order=root['world']['categories'], conflict_order=ctx['audit']['list_order'],
                              placebo_order=root['world']['categories'])
            case = data.case_from_a_task(bundle, root, orders, order=order, authority=authority,
                                         wording=wording, protocol=protocol)
        else:
            root = dict(base['task'], authority=authority)
            case = data.case_from_b_task(bundle, root, wording=wording)
            if view == 'chart_only':
                lines = case['prompt'].splitlines()
                if sum(line.startswith('REPORT BETA: ') for line in lines) != 1:
                    raise ValueError('Task B report declaration missing')
                case['prompt'] = '\n'.join('The chart contains Alpha and Beta integer counts in [10,90].'
                    if line.startswith('The chart contains Alpha and Beta values. The separate report') else line
                    for line in lines if not line.startswith('REPORT BETA: '))
        result[view] = case
    return result


def _requests(spec, view):
    authority = view_authority(view)
    for draw in range(spec['draws']):
        metadata = {k:spec[k] for k in ('task','panel','root_id','stratum')}
        yield dict(metadata, view=view, authority=authority, draw=draw,
                   request_key=f"{spec['root_id']}/{view}/d{draw:02d}",
                   seed=H(NS,spec['task'],spec['panel'],spec['root_id'],authority,view,draw))


def freeze(bundle, out, *, excluded_world_keys=(), font=None):
    from . import data
    out.mkdir(parents=True,exist_ok=True)
    marker = out/'FREEZE.json'
    if marker.exists():
        report = json.loads(marker.read_text())
        if any(sha(out/name)!=digest for name,digest in report['files'].items()):
            raise ValueError('Evaluation freeze changed')
        return report
    blueprint = json.loads((bundle/'config/dataset_blueprint.json').read_text())
    history = set(excluded_world_keys)
    seen = set()
    by_stratum = defaultdict(list)
    counts = defaultdict(int)
    with (out/'cases.jsonl.tmp').open('w') as fc, (out/'requests.jsonl.tmp').open('w') as fr:
        for spec in specs(bundle):
            for attempt in range(1000):
                seed = H(NS,spec['task'],spec['panel'],spec['stratum'],spec['index'],attempt)
                slot = dict(spec, world_seed=seed, permutation_seed=H(NS,'ORDER',spec['root_id'],attempt),
                            slot=spec['index'])
                if spec['panel']=='OOD_LABEL':
                    rng = random.Random(H(NS,spec['task'],spec['panel'],spec['root_id'],'LABEL'))
                    slot['labels'] = rng.sample(blueprint['OOD_LABEL_pool'], spec['n'])
                try:
                    views = _cases(bundle,slot)
                except ValueError as exc:
                    if not str(exc).startswith(('NO_CHART_COUNTERFACTUAL','NO_REPORT_COUNTERFACTUAL','NO_EXACT_PAIR:')):
                        raise
                    continue
                keys = {data.world_query_key(case['task']) for case in views.values()}
                if not keys.intersection(history) and not keys.intersection(seen):
                    break
            else:
                raise ValueError('Collision/structural cap for '+spec['root_id'])
            seen.update(keys)
            if spec['panel']=='AUTH_MAIN':
                by_stratum[spec['task'],spec['stratum']].append(spec['root_id'])
            for view,case in views.items():
                handle = data.materialize(bundle,case,out/'images',font=font)
                handle['image_file'] = str(Path(handle['image_file']).relative_to(out.resolve()))
                fc.write(encode(dict(root_id=spec['root_id'],view=view,world_seed=seed,attempt=attempt,
                                     keys=sorted(keys),materialized=handle))+'\n')
                for request in _requests(spec,view):
                    fr.write(encode(request)+'\n')
                    counts[(spec['task'],spec['panel'])]+=1
    for name in ('cases.jsonl','requests.jsonl'):
        os.replace(out/(name+'.tmp'),out/name)
    transfer = sorted(root for (task,_),roots in by_stratum.items()
                      for root in sorted(roots,key=lambda r:H(NS,'TRANSFER',task,r))[:16])
    (out/'world_keys.jsonl').write_text(''.join(encode(key)+'\n' for key in sorted(seen)))
    (out/'transfer_roots.json').write_text(encode(transfer)+'\n')
    expected = {'A_TIES':4352,'B_VALUES':4096}
    for task, target in expected.items():
        if sum(v for (t,p),v in counts.items() if t==task and p not in ('DEV','CALIB'))!=target or counts[task,'DEV']!=64:
            raise ValueError('Incomplete endpoint evaluation design')
    report = dict(files={n:sha(out/n) for n in ('cases.jsonl','requests.jsonl','transfer_roots.json','world_keys.jsonl')},
                  counts={f'{t}/{p}':n for (t,p),n in counts.items()},distinct_world_keys=len(seen),
                  excluded_world_keys=len(history), model_calls=0)
    tmp = marker.with_suffix('.tmp')
    tmp.write_text(encode(report)+'\n')
    os.replace(tmp,marker)
    return report
