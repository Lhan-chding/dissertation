"""Construct deterministic private cases and project only registered inputs to the model."""
from __future__ import annotations

import hashlib
import importlib
import itertools
import json
import os
import random
import sys
import tempfile
from contextlib import ExitStack
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False,
                                     allow_nan=False).encode()).hexdigest()


@lru_cache(maxsize=1)
def modules(bundle):
    bundle = Path(bundle).resolve()
    legacy = bundle / 'reference/cluster_sources/locked_dependencies/legacy_files'
    for path in (legacy / 'vendor/native_src', legacy / 'vendor/probe_ref', legacy,
                 bundle / 'tools', bundle / 'tools/task_b'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    return SimpleNamespace(design=importlib.import_module('data_design'),
                           pairs=importlib.import_module('build_paired_orders'),
                           b=importlib.import_module('task_b_core'),
                           render=importlib.import_module('order_probe.render').render,
                           templates=json.loads((bundle / 'config/authority_templates.json').read_text()))


def world_query_key(task):
    world, query = task['world'], dict(task['query'])
    names = world['categories']
    if 'selected_categories' in query:
        query['selected_categories'] = sorted(names.index(c) for c in query['selected_categories'])
    key = {'world': dict(world, categories=list(range(len(names)))), 'query': query}
    if 'report_beta' in task:
        key['report_beta'] = [task['report_beta'][c] for c in names]
    return digest(key)


def replace_one(prompt, old, new):
    if prompt.count(old) != 1:
        raise ValueError('expected exactly one template occurrence: ' + old)
    return prompt.replace(old, new, 1)


def _style(prompt, templates, task, original, authority, wording, protocol):
    spec = templates[task]
    replacement = spec['canonical'] if wording is None else spec['OOD_WORDING'][wording]
    prompt = replace_one(prompt, original, replacement[authority])
    if protocol:
        field_order = templates['PROTOCOL'][protocol]
        if task == 'A_TIES':
            prompt = replace_one(prompt, 'Use these fields in the following suggested order; work is optional:',
                                 'Use the following field definitions:')
        prompt += '\n' + field_order
    return prompt


def case_from_a_task(bundle, task, orders, *, order, authority, wording=None, protocol=None):
    m = modules(bundle)
    if authority not in ('chart', 'list') or (order == 'no_list' and authority == 'list'):
        raise ValueError('invalid A authority/list')
    names = task['world']['categories']
    public_order = names if order == 'no_list' else orders[order + '_order']
    if len(public_order) != len(names) or set(public_order) != set(names):
        raise ValueError('incomplete public order')
    ctx = m.design._context(task, order, 'SR_RULE', 0, public_order, omit_list=order == 'no_list')
    authorized_order = public_order if authority == 'list' else names
    selected, answer = m.pairs.oracle(task, authorized_order)
    induced = m.design.induced_choice(task, authorized_order)
    if set(selected) != set(induced):
        raise ValueError('independent authorized oracles disagree')
    beta = dict(zip(names, task['world']['series']['Beta']))
    gold = {'selected': selected, 'answer': str(answer), 'bindings': {c: str(beta[c]) for c in selected}}
    spec = m.templates['A_TIES']
    prompt = _style(ctx['prompt'], m.templates, 'A_TIES', spec['replace_exactly_once'],
                    authority, wording, protocol)
    return dict(task_name='A_TIES', task=task, gold=gold, orders=orders, audit=ctx['audit'],
                authority=authority, prompt=prompt, assistant_prefill=ctx['assistant_prefill'])


def _ood_a(d, task, r):
    # 4_choose_3 has the same base Alpha/Beta construction as 4_choose_1.
    # Single-item and three-item boundary sums are unique iff individual Betas are unique.
    task['query']['k'] = len(task['strictly_better_indices']) + r
    gold = d.oracle_sort(task['world'], task['query'])
    if gold != d.oracle_enumerate(task['world'], task['query']):
        raise ValueError('OOD world oracle disagreement')
    boundary_values = [task['world']['series']['Beta'][i] for i in task['boundary_indices']]
    sums = [sum(combo) for combo in itertools.combinations(boundary_values, r)]
    if len(set(sums)) != len(sums):
        raise ValueError('OOD ambiguous aggregate')
    task.update(gold=gold, r=r, required_from_boundary=r, structure=f'4_choose_{r}')
    task.update(world_query_key=d._hash(dict(world=task['world'], query=task['query'])),
                unlabeled_world_query_key=world_query_key(task))
    return task


def _labels_by_position(names, labels):
    if len(labels) != len(names) or len(set(labels)) != len(labels) or not all(type(c) is str and c for c in labels):
        raise ValueError('invalid replacement labels')
    return dict(zip(names, labels))


@lru_cache(maxsize=40)
def _a_world_orders(bundle, packed_slot, n):
    slot = json.loads(packed_slot)
    m = modules(bundle)
    st, seed, idx = slot['structure'], slot['world_seed'], slot.get('slot', 0)
    task = m.design.make_world('SRRM', idx, n, '4_choose_1' if st == '4_choose_3' else st,
                               master_seed=seed, direction=slot['direction'], aggregate=slot['aggregate'])
    if task['structural_attempt'] >= 1000:
        raise ValueError('world structural rejection cap exceeded')
    task.update(root_id=slot['root_id'], qid=slot['root_id'] + '_base')
    if 'labels' in slot:
        names = task['world']['categories']
        _labels_by_position(names, slot['labels'])
        task['world']['categories'] = list(slot['labels'])
        task = m.design._derive(task)
    if st == '4_choose_3':
        task = _ood_a(m.design, task, 3)
    names = task['world']['categories']
    if slot.get('planned_conflict', True) and n == 8:
        orders = m.pairs.pair_orders(task, slot['permutation_seed'])
    elif slot.get('planned_conflict', True) and n == 10:
        # OOD tests the authority pair only. Sample a conflict without an n! allocation.
        rng = random.Random(slot['permutation_seed'])
        for attempt in range(1000):
            shuffled = rng.sample(names, n)
            selected, answer = m.pairs.oracle(task, shuffled)
            if set(selected) != set(task['gold']['selected']) and str(answer) != task['gold']['answer']:
                break
        else:
            raise ValueError('OOD conflict order rejection cap exceeded')
        orders = dict(chart_order=names, conflict_order=shuffled, order_attempts=attempt + 1)
    else:
        orders = dict(chart_order=names, conflict_order=names, placebo_order=names)
    return task, orders


def build_a_case(bundle, slot, *, order='conflict', authority='chart', n=8, wording=None, protocol=None):
    fields = ('root_id','structure','world_seed','slot','direction','aggregate','permutation_seed',
              'planned_conflict','labels')
    packed = json.dumps({k:slot[k] for k in fields if k in slot}, sort_keys=True)
    task, orders = _a_world_orders(bundle, packed, n)
    return case_from_a_task(bundle, task, orders, order=order, authority=authority,
                            wording=wording, protocol=protocol)


def case_from_b_task(bundle, task, *, wording=None, protocol=None):
    m = modules(bundle)
    case = m.b.package_case(task)
    auth = task['authority']
    prompt = _style(case['public']['prompt'], m.templates, 'B_VALUES', m.b.AUTHORITY_SENTENCES[auth],
                    auth, wording, protocol)
    return dict(task_name='B_VALUES', task=task, gold=case['gold'], authority=auth,
                prompt=prompt, assistant_prefill=case['public']['assistant_prefill'], audit={})


def build_b_case(bundle, slot, *, authority='chart', wording=None, protocol=None):
    m = modules(bundle)
    k = slot.get('k') or int(slot['structure'].split('_')[0][1:])
    sign = slot.get('delta_sign')
    if sign is None:
        sign = {'report_higher': 1, 'report_lower': -1}[slot['direction']]
    task = m.b.generate_case(slot['world_seed'], k, slot['aggregate'], slot['planned_conflict'],
                             authority, sign, slot['root_id'])['task']
    if 'labels' in slot:
        mapping = _labels_by_position(task['world']['categories'], slot['labels'])
        task['world']['categories'] = list(slot['labels'])
        task['report_beta'] = {mapping[c]: value for c, value in task['report_beta'].items()}
        query = task['query']
        query['selected_categories'] = [mapping[c] for c in query['selected_categories']]
    return case_from_b_task(bundle, task, wording=wording, protocol=protocol)


@lru_cache(maxsize=8)
def _resolve_font(font):
    explicit = font or os.environ.get('SRRM_FONT')
    path = Path(explicit or '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf')
    if not path.is_file() and explicit is None:
        from importlib.util import find_spec
        spec = find_spec('matplotlib')
        if spec and spec.origin:
            path = Path(spec.origin).parent / 'mpl-data/fonts/ttf/DejaVuSans.ttf'
    return path, hashlib.sha256(path.read_bytes()).hexdigest()


def materialize(bundle, case, image_dir, font=None):
    directory = Path(image_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    font_path, font_sha = _resolve_font(font)
    world = case['task']['world']
    path = directory / (digest({'world': world, 'font': font_sha, 'renderer': 'order_probe_v1'}) + '.png')
    if not path.exists():
        fd, tmp = tempfile.mkstemp(suffix='.png', dir=directory)
        os.close(fd)
        try:
            modules(bundle).render(case['task'], tmp, str(font_path))
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)
    image_sha = hashlib.sha256(path.read_bytes()).hexdigest()
    public = {k: case[k] for k in ('prompt', 'assistant_prefill')}
    input_id = digest(dict(public, image_sha256=image_sha))
    private = {k: v for k, v in case.items() if k not in public}
    case_id = digest(dict(private, input_id=input_id))
    return dict(public, image_file=str(path), image_sha256=image_sha, input_id=input_id,
                case_id=case_id, private_case=private, authority=case['authority'], font_sha256=font_sha)


@lru_cache(maxsize=1)
def _schedule(bundle):
    config = Path(bundle) / 'config'
    slots, assignments = defaultdict(list), {}
    for row in (config / 'base_slots.jsonl').read_text().splitlines():
        s = json.loads(row)
        slots[s['task'],s['parent'],s['replicate'],s['step']].append(s)
    for row in (config / 'authority_assignment/m50_assignment.jsonl').read_text().splitlines():
        s = json.loads(row)
        if s['root_id'] in assignments:
            raise ValueError('duplicated M50 world')
        assignments[s['root_id']] = s
    return slots, assignments


def _make_groups(bundle, image_dir, task, parent, replicate, arm, step, font=None):
    slots, assignments = _schedule(bundle)
    allowed = ('C100','M50','MZERO_L') + (('ALIGN','PLACEBO') if task == 'A_TIES' else ())
    group_slots = sorted(slots[task,parent,replicate,step], key=lambda s: s['slot'])
    if arm not in allowed or [s['slot'] for s in group_slots] != list(range(16)):
        raise ValueError('unregistered training path/step')
    groups = []
    for slot in group_slots:
        a = assignments[slot['root_id']]
        if a['source_group_id'] != slot['group_id'] or a['group_seed'] != slot['group_seed']:
            raise ValueError('authority schedule identity mismatch')
        auth = a['authority'] if arm in ('M50','MZERO_L') else 'chart'
        if task == 'A_TIES':
            order = {'ALIGN':'chart', 'PLACEBO':'placebo'}.get(arm, 'conflict')
            case = build_a_case(bundle, slot, authority=auth, order=order)
        else:
            if auth == 'list':
                raise ValueError('task B requires report as alternate')
            case = build_b_case(bundle, slot, authority=auth)
        gid = replace_one(slot['group_id'], '/TEMPLATE/', '/' + arm + '/')
        groups.append(dict(slot, **materialize(bundle, case, image_dir, font), arm=arm,
                           group_id=gid, request_ids=[gid + f'/d{i:02d}' for i in range(8)]))
    return groups


def _line(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n'


def _file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1 << 20), b''):
            h.update(part)
    return h.hexdigest()


def _step_file(task, parent, replicate, arm, step):
    if task not in ('A_TIES','B_VALUES') or parent not in ('b0','b1') or replicate not in (1,2,3):
        raise ValueError('invalid training cell')
    arms = ('C100','M50','MZERO_L') + (('ALIGN','PLACEBO') if task == 'A_TIES' else ())
    if arm not in arms or type(step) is not int or not 1 <= step <= 24:
        raise ValueError('invalid arm or step')
    return f'groups/{task}/{parent}/r{replicate}/{arm}/s{step:02d}.jsonl'


def training_groups(bundle, image_dir, task, parent, replicate, arm, step, font=None):
    modules(bundle)
    run = Path(os.environ.get('SRRM_RUN_ROOT', Path(image_dir).resolve().parent))
    design = run / 'training_design'
    if not design.exists() and not (run / 'DESIGN_FREEZE.json').exists():
        return _make_groups(bundle, image_dir, task, parent, replicate, arm, step, font)
    rel = _step_file(task, parent, replicate, arm, step)
    path = design / rel
    manifest = json.loads((design / 'manifest.json').read_text())
    if _file_sha(path) != manifest['step_files'][rel]:
        raise ValueError('frozen training step content changed')
    rows = []
    for value in path.read_text().splitlines():
        row = json.loads(value)
        row['image_file'] = str(run / row['image_file'])
        rows.append(row)
    return rows


def freeze_training(bundle, run, font=None):
    """Construct once per world, stream all joined manifests, publish only the complete design."""
    import fcntl
    run = Path(run).resolve()
    run.mkdir(parents=True, exist_ok=True)
    design = run / 'training_design'
    with (run / '.training_design.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = design / 'manifest.json'
        if not manifest.exists():
            # Staging can survive an interruption; publication always uses a new directory.
            stage = Path(tempfile.mkdtemp(prefix='.training_design-', dir=run))
            slots, _ = _schedule(bundle)
            counts = defaultdict(int)
            seen = defaultdict(set)
            occupied = {}
            files = {}
            index_names = ('cases_private','inputs_public','images_manifest','all_requests','worlds')
            with ExitStack() as stack:
                streams = {k: stack.enter_context((stage / (k+'.jsonl')).open('w')) for k in index_names}
                def record(index, uid, row):
                    if uid not in seen[index]:
                        streams[index].write(_line(row))
                        seen[index].add(uid)
                        counts[index] += 1
                for task, parent, replicate, step in sorted(slots):
                    arms = ('C100','M50','MZERO_L') + (('ALIGN','PLACEBO') if task == 'A_TIES' else ())
                    for arm in arms:
                        rel = _step_file(task,parent,replicate,arm,step)
                        path = stage / rel
                        path.parent.mkdir(parents=True, exist_ok=True)
                        with path.open('w') as output:
                            for g in _make_groups(bundle,run/'images',task,parent,replicate,arm,step,font):
                                g['image_file'] = Path(g['image_file']).relative_to(run).as_posix()
                                output.write(_line(g))
                                private = g['private_case']
                                key = world_query_key(private['task'])
                                if occupied.setdefault(key, g['root_id']) != g['root_id']:
                                    raise ValueError('duplicate training world: ' + g['root_id'])
                                record('worlds',g['root_id'],dict(root_id=g['root_id'], unlabeled_world_query_key=key,
                                        structural_rejections=private['task'].get('structural_attempt',0)))
                                record('images_manifest',g['image_file'],{k:g[k] for k in ('image_file','image_sha256','font_sha256')})
                                record('inputs_public',g['input_id'],{k:g[k] for k in ('input_id','image_file','image_sha256','prompt','assistant_prefill')})
                                record('cases_private',g['case_id'],dict(private,case_id=g['case_id'],input_id=g['input_id']))
                                for draw, request_id in enumerate(g['request_ids']):
                                    if request_id in seen['all_requests']:
                                        raise ValueError('duplicate scientific request')
                                    r = {k:g[k] for k in ('group_id','group_seed','case_id','input_id','root_id','task','parent','arm','step','replicate','train_seed','slot','authority')}
                                    record('all_requests',request_id,dict(r,request_id=request_id,draw=draw,draw_seed=g['draw_seeds'][draw]))
                        files[rel] = _file_sha(path)
            if (len(files),counts['all_requests'],counts['worlds']) != (1152,147456,4608):
                raise ValueError('training design does not cover the registered matrix')
            meta = dict(schema='srrm-training-design-v1', counts=dict(counts), step_files=files,
                        indexes={k+'.jsonl':_file_sha(stage/(k+'.jsonl')) for k in index_names})
            (stage / 'manifest.json').write_text(_line(meta))
            stage.rename(design)
        meta = json.loads(manifest.read_text())
        return dict(path=str(manifest), sha256=_file_sha(manifest), counts=meta['counts'],
                    worlds=str(design/'worlds.jsonl'))


@lru_cache(maxsize=1)
def _historical_indexes(bundle):
    project = Path('/projects/_ssd/varunssd/louis-ssvc')
    local = Path(__file__).resolve().parents[2]
    old_run = project / 'sr_ord_train_20261103/package_v2'
    local_old = local / '.worktrees/sr-ord-train-20261103/sr_ord_train'
    satdose = 'sr_satdose_20261112'
    pins = json.loads(Path(__file__).with_name('asset_pins.json').read_text())
    def source(expected, *choices):
        for path in choices:
            if path.is_file() and _file_sha(path) == expected:
                return path
        raise FileNotFoundError('missing verified historical exclusion source: ' + ', '.join(map(str,choices)))
    ord_cases = source('b2348d4329c6187c4f21135a437b8ee96074d7168374753ceab1b0b2c8af078f',
                       old_run/'frozen/private_cases.jsonl', local_old/'frozen/private_cases.jsonl')
    sat_cases = source(pins['legacy_files']['private_cases.jsonl'],
                       project/satdose/'prepared_data_v1/private_cases.jsonl',
                       local/'artifacts'/satdose/'delivery_20261207/evidence/cluster/private_cases.jsonl')
    open_facts = source('499049d07b8e82dc2dc9e12bc3e3ab56c3fa2acf908f6da401fb8db4feb8016e',
                        old_run/'history/open_world_hashes.json', local_old/'history/open_world_hashes.json')
    sources = [ord_cases,sat_cases,open_facts]
    worlds = set()
    facts = set(json.loads(open_facts.read_text()))
    for path in (ord_cases,sat_cases):
        with path.open() as stream:
            for line in stream:
                task = json.loads(line)['task']
                worlds.add(world_query_key(task))
                facts.add(_chart_fact_key(task))
    return frozenset(worlds), frozenset(facts), {str(p):_file_sha(p) for p in sources}


def _chart_fact_key(task):
    series = task['world']['series']
    return digest(sorted(zip(series['Alpha'],series['Beta'])))


def historical_world_keys(bundle, run=None):
    return _historical_indexes(bundle)[0]


def verify_historical_training(bundle, run):
    keys, facts, sources = _historical_indexes(bundle)
    seen = set()
    path = Path(run) / 'training_design/cases_private.jsonl'
    with path.open() as stream:
        for line in stream:
            task = json.loads(line)['task']
            root = task['root_id']
            if root in seen:
                continue
            seen.add(root)
            if world_query_key(task) in keys or _chart_fact_key(task) in facts:
                raise ValueError('training world overlaps a historical world: ' + root)
    if len(seen) != 4608:
        raise ValueError('incomplete training set while checking historical exclusions')
    return dict(checked_training_roots=len(seen), excluded_archived_world_queries=len(keys),
                excluded_archived_chart_fact_multisets=len(facts), sources=sources, overlaps=0)
