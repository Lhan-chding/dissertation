"""Freeze shared feedback evaluation inputs on CPU, including the two historical bridges."""
from __future__ import annotations

import csv
import importlib.util
import json
import os
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from sr_rule_mechanism.runtime import data, probe_cases
from sr_rule_mechanism.runtime.evaluation_panels import encode, sha

TASK = {'A': 'A_TIES', 'B': 'B_VALUES'}
ALT = {'A': 'list', 'B': 'report'}
LEGACY = {
    'chart': 'Break ranking ties by printed left-to-right order.',
    'list': 'Break ranking ties by the order of category names in the public ranking list below, from first to last.',
}
PUBLIC = ('prompt', 'image_file', 'image_sha256', 'assistant_prefill')
OLD_DESIGN = '4eefaa589850d27f8fe1cf02ed66ec213d5ad6273924cb0b65054f84309ad653'


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def rows(path):
    with path.open(encoding='utf8') as stream:
        for line in stream:
            yield json.loads(line)


def write(path, records):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf8') as stream:
        for record in records:
            stream.write(encode(record) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def schedules(plan):
    spec = importlib.util.spec_from_file_location('feedback_schedules', plan / 'tools/schedules.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    check((module.EXPID, module.SEED) == ('SR-RULE-FEEDBACK-20261215', 2026120711), 'schedule namespace')
    return module.H


def _load(run, name):
    base = Path(run) / 'panels'
    manifest = json.loads((base / 'manifest.json').read_text())
    digest = manifest['files'][name]
    check(sha(base / name) == digest, f'changed frozen panel {name}')
    return rows(base / name)


def requests(run, task, panel):
    """Return one record per draw, shared across endpoints. No model sees private metadata."""
    for row in _load(run, f'{task}_{panel}.jsonl'):
        seeds = row.pop('seeds')
        for draw, seed in enumerate(seeds):
            yield dict(row, draw=draw, seed=seed)


def mechanism(run, task):
    """32 balanced roots, both authorizations. The first four per stratum are also free draws."""
    return _load(run, f'{task}_mechanism.jsonl')


def _handle(public, private):
    inp = {k: public[k] for k in PUBLIC}
    identity = data.digest({k: v for k, v in inp.items() if k != 'image_file'})
    return dict(inp, private_case=private, authority=private['authority'], input_id=identity,
                case_id=data.digest(dict(private, input_id=identity)))


def _pair_check(task, pair, template):
    c, x = pair['C'], pair['X']
    check(c['authority'] == 'chart' and x['authority'] == ALT[task], 'authority')
    check(c['assistant_prefill'] == x['assistant_prefill'] == '{', 'unexpected prefill')
    check(data.replace_one(c['prompt'], template['chart'], template[ALT[task]]) == x['prompt'],
          'canonical prompts differ outside the authority clause')
    check(data.world_query_key(c['task']) == data.world_query_key(x['task']), 'unpaired world')
    world, query = c['task']['world'], c['task']['query']
    names = world['categories']
    beta = dict(zip(names, world['series']['Beta'], strict=True))
    for side, case in pair.items():
        if task == 'A':
            order = names if side == 'C' else case['audit']['list_order']
            sign = -1 if query['direction'] == 'largest' else 1
            alpha = dict(zip(names, world['series']['Alpha'], strict=True))
            selected = sorted(order, key=lambda n: sign * alpha[n])[:query['k']]
        else:
            selected = query['selected_categories']
        values = beta if task == 'A' or side == 'C' else case['task']['report_beta']
        gold = case['gold']
        check(set(gold['selected']) == set(selected), 'unverified selected set')
        bindings = {n: values[n] for n in selected}
        total = Fraction(sum(bindings.values()), len(selected) if query['aggregate'] == 'mean' else 1)
        check({n: Fraction(str(v)) for n, v in gold['bindings'].items()} == bindings
              and Fraction(str(gold['answer'])) == total, 'unverified bindings/answer')
    check(Fraction(str(c['gold']['answer'])) != Fraction(str(x['gold']['answer'])), 'not a conflict')
    if task == 'A':
        check(set(c['gold']['selected']) != set(x['gold']['selected']), 'equivalent A')
    else:
        delta = [x['task']['report_beta'][n] - beta[n] for n in selected]
        check(all(d * c['task']['delta_sign'] > 0 for d in delta) and len(set(delta)) > 1, 'invalid B')


def _aliases(task, pair, template, first):
    meanings = {
        'A': {'C': 'the category order on the chart axis from left to right',
              'X': 'the order in the public category list from first to last'},
        'B': {'C': 'the Beta values in the chart', 'X': 'the Beta values in the report'},
    }[task]
    names = ('North', 'South') if first == 'North' else ('South', 'North')
    for north in 'CX':
        mapping = {'North': north, 'South': 'X' if north == 'C' else 'C'}
        definitions = ' '.join(f'{k} means {meanings[mapping[k]]}.' for k in names)
        for code, side in mapping.items():
            source = pair[side]
            view = f'North_{north}_{code}'
            meta = dict(north=north, code=code, first=first)
            action = (f'Break ranking ties using {code}.' if task == 'A'
                      else f'Use {code} for the requested calculation.')
            prompt = data.replace_one(source['prompt'], template[source['authority']], definitions + ' ' + action)
            yield 'ALIAS', view, side, _handle(dict(source, prompt=prompt), source['private_case']), meta
            prompt = (f'{definitions} Which source does {code} refer to? '
                      f'Reply with exactly one word, chart or {ALT[task]}.')
            public = dict(prompt=prompt, image_file=None, image_sha256=None, assistant_prefill='')
            private = dict(authority=source['authority'], task_name='MAP_ONLY')
            yield 'MAP_ONLY', view, side, _handle(public, private), meta


def _new_pair(bundle, H, task, panel, st, index, used, facts):
    root = f'SRRF20261215_{task}_{panel}_{st}_{index:03d}'
    template = data.modules(bundle).templates[TASK[task]]['canonical']
    for attempt in range(1000):
        key = H('world', task, panel, st, index, attempt)
        order_key = H('order', task, panel, st, index, attempt)
        slot = dict(root_id=root, structure=st, world_seed=key, permutation_seed=order_key,
                    slot=index, planned_conflict=True, delta_sign=(-1, 1)[index % 2],
                    direction=('largest', 'smallest')[index % 2],
                    aggregate=('sum', 'mean')[index // 2 % 2] if task == 'A' else st.split('_')[1])
        try:
            if task == 'A':
                c = data.build_a_case(bundle, slot)
                x = data.case_from_a_task(bundle, c['task'], c['orders'], order='conflict', authority='list')
            else:
                c = data.build_b_case(bundle, slot)
                x = data.case_from_b_task(bundle, dict(c['task'], authority='report'))
        except ValueError as exc:
            if str(exc).startswith(('NO_EXACT_PAIR:', 'world structural rejection cap')):
                continue
            raise
        case = c['task']
        world, fact = data.world_query_key(case), data._chart_fact_key(case)
        if world in used or fact in facts:
            continue
        pair = {'C': c, 'X': x}
        _pair_check(task, pair, template)
        used.add(world)
        facts.add(fact)
        return dict(root_id=root, unlabeled_world_query_key=world, chart_fact_key=fact,
                    world_seed=key, permutation_seed=order_key, attempt=attempt, index=index,
                    structural_attempt=case.get('structural_attempt', 0), stratum=st, panel=panel, task=task), pair
    raise ValueError('generation cap: ' + root)


def _row(task, panel, root, st, side, view, handle, seeds, base, **meta):
    return dict(task=task, panel=panel, root_id=root, stratum=st, authority=side, view=view,
                materialized=handle, seeds=seeds, image_root=str(base), **meta)


def _new(bundle, out, H, used, facts, tables, mech):
    specs = json.loads((bundle / 'config/experiment.json').read_text())['tasks']
    for task, name in TASK.items():
        template = data.modules(bundle).templates[name]['canonical']
        for panel, size in [('MAIN2', 64), ('ALIAS', 16), ('E1_FREE', 8)]:
            if task == 'A' and panel == 'E1_FREE':
                continue
            for st in specs[name]['strata']:
                for i in range(size):
                    rec, cases = _new_pair(bundle, H, task, panel, st, i, used, facts)
                    root = rec['root_id']
                    pair = {s: data.materialize(bundle, case, out / 'images') for s, case in cases.items()}
                    check(pair['C']['image_sha256'] == pair['X']['image_sha256'], 'paired image')
                    views = [(panel, s, s, h, {}) for s, h in pair.items()]
                    if panel == 'ALIAS':
                        views.extend(_aliases(task, pair, template, ('North', 'South')[i // 4 % 2]))
                    for p, view, side, h, metadata in views:
                        if p == 'E1_FREE':
                            mech[task].append(dict(root_id=root, structure=st, authority=h['authority'],
                                input_id=h['input_id'], free_rank=i, split=p, private_case=h['private_case'],
                                public={k: h[k] for k in PUBLIC}, attempt=rec['attempt'],
                                unlabeled_world_query_key=rec['unlabeled_world_query_key']))
                            if i >= 4:
                                continue
                        count = {'MAIN2': 4, 'ALIAS': 2, 'MAP_ONLY': 1, 'E1_FREE': 1}[p]
                        seeds = [H('eval', task, p, root, view, d) for d in range(count)]
                        tables[task, p].append(_row(task, p, root, st, side, view, h, seeds, out, **metadata))
                    yield rec
            print('Prepared', task, panel, flush=True)


def _bridge(tables, canonical, root, st, h, base, seeds, panel):
    original = LEGACY if panel == 'BRIDGE_96' else canonical
    auth = h['authority']
    side = 'C' if auth == 'chart' else 'X'
    check(h['assistant_prefill'] == '{', 'bridge prefill changed')
    for label, template in [('OLD', LEGACY), ('NEW', canonical)]:
        prompt = data.replace_one(h['prompt'], original[auth], template[auth])
        handle = _handle(dict(h, prompt=prompt), h['private_case'])
        tables['A', panel].append(_row('A', panel, root, st, side, label + '_' + side,
                                        handle, seeds, base, original_input_id=h['input_id']))


def _legacy96(base, tables, canonical):
    pins = json.loads(Path(data.__file__).with_name('asset_pins.json').read_text())['legacy_files']
    for name, digest in {
        'inputs.jsonl': pins['inputs.jsonl'], 'private_cases.jsonl': pins['private_cases.jsonl'],
        'main_manifest.jsonl': 'cf4c4fd307d90de3475c5e01885b92196dbf0e481c84461f626246befd77d884',
        'images.jsonl': '5de880a044be6a2056b1834f40100a14e41480c507681b219c02197082a402e0'
    }.items():
        check(sha(base / name) == digest, f'changed legacy {name}')
    images = {r['image_file']: r for r in rows(base / 'images.jsonl')}
    inputs = {r['input_id']: r for r in rows(base / 'inputs.jsonl')}
    private = {r['case_id']: r for r in rows(base / 'private_cases.jsonl')}
    groups = defaultdict(dict)
    for row in rows(base / 'main_manifest.jsonl'):
        if (row['panel'], row['arm'], row['step']) != ('authority8', 'T1', 24):
            continue
        gid = row['root_id'], row['view'], row['structure'], row['case_id'], row['input_id']
        key = row['start_seed'], row['draw']
        check(key not in groups[gid], 'duplicate authority8 request')
        groups[gid][key] = row['seed']
    check(len(groups) == 192, 'missing authority8 cases')
    for (root, auth, st, cid, iid), draws in groups.items():
        seeds = [draws[11031, i] for i in range(2)]
        check(len(draws) == 4 and seeds == [draws[11032, i] for i in range(2)], 'authority8 seed')
        source, item = private[cid], inputs[iid]
        task = source['task']
        check(source['input_id'] == iid and task['root_id'] == root and task.get('authority', 'chart') == auth,
              'authority8 join')
        names = task['world']['categories']
        beta = dict(zip(names, task['world']['series']['Beta'], strict=True))
        gold = dict(task['gold'], bindings={n: str(beta[n]) for n in task['gold']['selected']})
        case = dict(task_name='A_TIES', authority=auth, task=task, audit=source['audit'], gold=gold,
                    orders=dict(chart_order=names, conflict_order=source['audit']['list_order']))
        h = dict(item, image_sha256=images[item['image_file']]['png_sha256'], private_case=case, authority=auth)
        _bridge(tables, canonical, root, st, h, base, seeds, 'BRIDGE_96')


def _reuse(old, bundle, tables, mech, H):
    check(sha(old / 'DESIGN_FREEZE.json') == OLD_DESIGN, 'old design')
    design = json.loads((old / 'DESIGN_FREEZE.json').read_text())
    used, facts, _ = data._historical_indexes(bundle)
    used, facts = set(used), set(facts)
    train = old / 'training_design'
    check(sha(train / 'manifest.json') == design['training_manifest']['sha256'], 'old training')
    check(sha(train / 'cases_private.jsonl') ==
          json.loads((train / 'manifest.json').read_text())['indexes']['cases_private.jsonl'], 'training cases')
    for r in rows(train / 'cases_private.jsonl'):
        used.add(data.world_query_key(r['task']))
        facts.add(data._chart_fact_key(r['task']))
    evaluation = old / 'evaluation/freeze'
    for name, digest in design['evaluation_manifest']['files'].items():
        check(sha(evaluation / name) == digest, 'changed historical evaluation ' + name)
    dev = {(r['root_id'], r['view']): r for r in rows(evaluation / 'requests.jsonl') if r['panel'] == 'DEV'}
    for r in rows(evaluation / 'cases.jsonl'):
        used.update(r['keys'])
        h = r['materialized']
        facts.add(data._chart_fact_key(h['private_case']['task']))
        req = dev.get((r['root_id'], r['view']))
        if req:
            task = req['task'][0]
            check(h['authority'] == req['authority'], 'DEV join')
            side = 'C' if h['authority'] == 'chart' else 'X'
            tables[task, 'DEV'].append(_row(task, 'DEV', req['root_id'], req['stratum'], side, side, h,
                                           [req['seed']], evaluation, original_request=req))
    probes = old / 'probe_inputs/probe_cases.jsonl'
    check(sha(probes) == design['probe_manifest']['sha256'], 'old probes')
    canonical = data.modules(bundle).templates['A_TIES']['canonical']
    for r in rows(probes):
        used.add(r['unlabeled_world_query_key'])
        facts.add(data._chart_fact_key(r['private_case']['task']))
        if r['split'] != 'PROBE_CONFIRM' or r['free_rank'] >= 8:
            continue
        mech['A'].append(r)
        root, auth, st = r['root_id'], r['authority'], r['structure']
        side = 'C' if auth == 'chart' else 'X'
        h = _handle(r['public'], r['private_case'])
        check(h['input_id'] == r['input_id'], 'PROBE_FREE input')
        seed = probe_cases.seed('A_TIES', 'PROBE_FREE', root, auth, 'natural', 0)
        if r['free_rank'] < 4:
            tables['A', 'E1_FREE'].append(_row('A', 'E1_FREE', root, st, side, side, h, [seed], probes.parent))
        _bridge(tables, canonical, root, st, h, probes.parent,
                [seed, H('eval', 'A', 'BRIDGE_32', root, side, 1)], 'BRIDGE_32')
    _legacy96(old.parent.parent / 'sr_satdose_20261112/prepared_data_v1', tables, canonical)
    return used, facts


def _validate(tables, mech, plan, bundle):
    counts = Counter()
    with (plan / 'config/evaluation.csv').open() as stream:
        entries = list(csv.DictReader(stream))
    expected = {(r['task'], r['panel']): tuple(int(r[k]) for k in ('roots', 'views', 'draws')) for r in entries}
    check(set(tables) == set(expected) and set(mech) == {'A', 'B'}, 'missing panel')
    checked = set()
    for (task, panel), records in tables.items():
        roots, views, draws = expected[task, panel]
        strata, streams = Counter(), {}
        grouped = defaultdict(dict)
        for r in records:
            root, view, st = r['root_id'], r['view'], r['stratum']
            check(view not in grouped[root], 'duplicate view')
            grouped[root][view] = r
            strata[st] += 1
            check(len(r['seeds']) == draws, 'draw count')
            for d, seed in enumerate(r['seeds']):
                if panel == 'BRIDGE_96':
                    key = root, d
                elif panel == 'BRIDGE_32':
                    key = root, r['authority'], d
                else:
                    key = root, view, d
                check(type(seed) is int and 0 <= seed < 2**63 and streams.setdefault(seed, key) == key,
                      'invalid seed or random stream collision')
            h = r['materialized']
            check(h['authority'] == ('chart' if r['authority'] == 'C' else ALT[task]), 'wrong authority')
            check(h['input_id'] == _handle(h, h['private_case'])['input_id'], 'input digest')
            if panel != 'MAP_ONLY':
                path = Path(r['image_root']) / h['image_file']
                k = path, h['image_sha256']
                if k not in checked:
                    check(sha(path) == h['image_sha256'], f'changed image {path}')
                    checked.add(k)
        check(len(strata) == 4 and set(strata.values()) == {roots * views // 4}, 'unbalanced strata')
        check(len(grouped) == roots and all(len(v) == views for v in grouped.values()), 'missing roots/views')
        for group in grouped.values():
            check(len({row['stratum'] for row in group.values()}) == 1, 'root strata differ')
            if panel != 'MAP_ONLY':
                canonical = data.modules(bundle).templates[TASK[task]]['canonical']
                for prefix in (['OLD_', 'NEW_'] if panel.startswith('BRIDGE') else ['']):
                    pair = {s: group[prefix+s]['materialized'] for s in 'CX'}
                    check(pair['C']['image_sha256'] == pair['X']['image_sha256'], 'authority image mismatch')
                    _pair_check(task, {s: dict(h['private_case'], prompt=h['prompt'],
                                     assistant_prefill=h['assistant_prefill']) for s, h in pair.items()},
                                LEGACY if prefix == 'OLD_' else canonical)
                if panel.startswith('BRIDGE'):
                    for side in 'CX':
                        check(group['OLD_'+side]['seeds'] == group['NEW_'+side]['seeds'], 'bridge pairing')
        counts[f'{task}/{panel}'] = len(records) * draws
    for task in TASK:
        check(len(mech[task]) == 64 and len({r['root_id'] for r in mech[task]}) == 32, 'E1 roots')
        check(len({(r['structure'], r['free_rank'], r['authority']) for r in mech[task]}) == 64, 'E1 ranks')
    logical = sum(counts[f"{r['task']}/{r['panel']}"] for r in entries)
    check(logical == sum(int(r['answers']) for r in entries) == 206720, 'logical count')
    return dict(counts), logical


def freeze(run, old, bundle, plan):
    from .common import save
    out = run / 'panels'
    out.mkdir(exist_ok=True, parents=True)
    marker = out / 'manifest.json'
    if marker.exists():
        manifest = json.loads(marker.read_text())
        check(all(sha(out / f) == d for f, d in manifest['files'].items()), 'frozen files changed')
        return manifest
    H = schedules(plan)
    tables, mech = defaultdict(list), defaultdict(list)
    used, facts = _reuse(old, bundle, tables, mech, H)
    n_old = len(used)
    write(out / 'worlds.jsonl', _new(bundle, out, H, used, facts, tables, mech))
    check(len(used) - n_old == 672, 'independent world count')
    counts, logical = _validate(tables, mech, plan, bundle)
    names = ['worlds.jsonl']
    for (task, panel), records in tables.items():
        names.append(f'{task}_{panel}.jsonl')
        write(out / names[-1], records)
    for task, records in mech.items():
        names.append(f'{task}_mechanism.jsonl')
        write(out / names[-1], records)
    result = dict(counts=counts, logical_answers=logical, independent_worlds=len(used)-n_old,
                  historical_exclusions=n_old, old_design_sha256=OLD_DESIGN, model_calls=0,
                  legacy_authority=LEGACY, current_authority=data.modules(bundle).templates['A_TIES']['canonical'],
                  bridge_prefill='{', bridge96_streams='Original authority8 seeds shared by both views and wordings',
                  bridge32_streams='PROBE_FREE natural then H(eval,A,BRIDGE_32,root,side,1), paired across wording',
                  files={name: sha(out / name) for name in names})
    save(marker, result, immutable=True)
    return result


if __name__ == '__main__':
    from .common import RUN, OLD, BUNDLE, PLAN
    print(encode(freeze(RUN, OLD, BUNDLE, PLAN)), flush=True)
