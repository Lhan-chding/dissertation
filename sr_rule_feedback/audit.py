"""P0. Reconstruct the previous single-seed study from its committed observations."""
from __future__ import annotations

import hashlib
import json
import os
import traceback
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

from sr_rule_mechanism.runtime import analysis, evaluation, scorer, training
from sr_rule_mechanism.runtime.probe_cases import save_json, seed
from sr_rule_mechanism.runtime.training import load_json, object_sha, read_rows, sha
from sr_rule_mechanism.runtime.training_backend import require
from sr_rule_speed import activation, single_results
from sr_rule_feedback.common import RUN, OLD, BUNDLE, PLAN

FREEZE = '4eefaa589850d27f8fe1cf02ed66ec213d5ad6273924cb0b65054f84309ad653'
ARCHIVE = 'd08f0b6ee0f5ec77b7f8c170abcf44e196db9dfbb283f42e929a71a72b1ba1a1'
SNAPSHOT = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'
POLICY = {'b0': 'bf54236906035d295d2616cc00d9ddf27094c6b572ddee8be3cc1b7c1a243fb6',
          'b1': 'eb456a12cc5a0e3955f424804366af6d13f009228e32abb92f672c06cc4a7424'}
DESIGN = OLD / 'evaluation/freeze'
OUT = RUN / 'audit'
HIST = OLD / 'analysis/single_seed'
BASE = PLAN / 'baseline'


def unique(rows, key, n=None):
    result = {}
    for row in rows:
        k = row[key]
        require(k not in result, f'duplicate {key}={k}')
        result[k] = row
    require(n is None or len(result) == n, f'expected {n} unique {key}, found {len(result)}')
    return result


def match(actual, expected, where):
    diff = {k: (v, actual.get(k)) for k, v in expected.items() if k not in actual or actual[k] != v}
    if diff:
        raise ValueError(f'{where}: expected/observed {str(diff)[:1800]}')


def check_file(path, digest):
    require(sha(path) == digest, f'digest mismatch {path}')


@lru_cache(maxsize=8192)
def image(path, digest):
    check_file(path, digest)


def oracle(case):
    """Recompute both targets without importing the world generator."""
    t, gold, auth = case['task'], case['gold'], case['authority']
    world, q = t['world'], t['query']
    names = world['categories']
    beta = dict(zip(names, world['series']['Beta'], strict=True))
    if case['task_name'] == 'A_TIES':
        alpha = dict(zip(names, world['series']['Alpha'], strict=True))
        sign = {'smallest': 1, 'largest': -1}[q['direction']]
        order = case['audit'].get('list_order') or names
        require(len(order) == len(names) == len(set(order)) and set(names) == set(order), 'bad list')
        choices = {source: sorted(keys, key=lambda c: sign * alpha[c])[:q['k']]
                   for source, keys in [('chart', names), ('list', order)]}
        targets = {source: {c: beta[c] for c in cats} for source, cats in choices.items()}
        if t.get('boundary'):
            require([c for c in names if c in t['boundary']] == t['boundary'], 'wrong tie order')
    else:
        require(auth == t['authority'], 'B authority')
        targets = {source: {c: values[c] for c in q['selected_categories']}
                   for source, values in [('chart', beta), ('report', t['report_beta'])]}
    target = targets[auth]
    answer = Fraction(sum(target.values()), {'sum': 1, 'mean': len(target)}[q['aggregate']])
    require(len(gold['selected']) == len(target) and set(gold['selected']) == set(target)
            and {k: Fraction(v) for k, v in gold['bindings'].items()} == target
            and Fraction(gold['answer']) == answer, f"oracle {t['root_id']}")
    return targets


def check_case(item, root):
    image(root / item['image_file'], item['image_sha256'])
    public = {k: item[k] for k in ('prompt', 'assistant_prefill', 'image_sha256')}
    require(object_sha(public) == item['input_id'] and item['authority'] == item['private_case']['authority']
            and object_sha(dict(item['private_case'], input_id=item['input_id'])) == item['case_id'],
            f"bad input or private case {item['input_id']}")
    return oracle(item['private_case'])


def rescore(raw, score, item, policy, reference, draw_seed, rid):
    try:
        training.validate_raw(raw)
        match(raw, dict(policy_sha256=policy, reference_sha256=reference, model_snapshot=SNAPSHOT,
                        seed=draw_seed, draw_seed=draw_seed, assistant_prefill=item['assistant_prefill']), rid)
        match(raw['model_input'], {k: item[k] for k in ('image_file', 'image_sha256', 'prompt')}, rid)
        result = scorer.score_response(raw['full_text'], item['private_case'], raw['finish_reason'], bundle=BUNDLE)
        # Canonicalize tuples from native measurements identically to the committed JSON.
        match(score, json.loads(training.canonical(result)), rid)
    except Exception as exc:
        raise ValueError(f'{rid}: {exc}') from exc


@lru_cache(maxsize=1)
def bindings():
    return load_json(OLD / 'resolved_bindings.json')


def training_path(spec):
    task, parent, arm = (spec[k] for k in ('task', 'parent', 'arm'))
    cell = f'{task}/{parent}/r1/{arm}'
    identity = {k: spec[k] for k in ('task', 'parent', 'arm', 'replicate', 'train_seed', 'run_id')}
    identity.update(design_freeze_sha256=FREEZE, bindings_sha256=sha(OLD / 'resolved_bindings.json'))
    files = load_json(OLD / 'training_design/manifest.json')['step_files']
    previous, policy = None, POLICY[parent]
    ref = bindings()['starts'][parent]['reference_sha256']
    batches, sources = [], []
    for step in range(25):
        folder = OLD / 'paths' / cell / f'step-{step:03d}'
        commit = folder / 'COMMIT.json'
        m = load_json(commit)
        match(m, dict(step=step, identity=identity, previous_commit_sha256=previous, reference_sha256=ref), folder)
        previous = sha(commit)
        # The GPU loader verifies checkpoint bytes only when the state is actually requested.
        if step in training.KEEP_STEPS:
            require((folder / 'state.pt').is_file(), f'missing checkpoint {folder}')
        if not step:
            require(m['policy_sha256'] == policy, f'wrong START {cell}')
            continue
        expected_files = {'INTENT.json', 'UPDATE.json', 'RAW.jsonl', 'GROUPS.jsonl', 'CASES.jsonl',
                          'SCORES.jsonl', 'TRACES.jsonl', 'RNG.pt'}
        require(set(m['artifact_sha256']) == expected_files, f'incomplete commit {folder}')
        def read_artifact(name):
            body = (folder / name).read_bytes()
            require(hashlib.sha256(body).hexdigest() == m['artifact_sha256'][name], f'digest {folder}/{name}')
            if name.endswith('.jsonl'):
                return map(json.loads, body.splitlines())
            return json.loads(body)

        check_file(folder / 'RNG.pt', m['artifact_sha256']['RNG.pt'])
        read_artifact('INTENT.json')
        match(read_artifact('UPDATE.json'), dict(step=step, sequence_denominator=128, optimizer_calls=1,
              scheduler_calls=1, backward_calls=128, policy_before_sha256=policy,
              policy_after_sha256=m['policy_sha256'], reference_sha256=ref), folder)
        relative = f'groups/{cell}/s{step:02d}.jsonl'
        plan = OLD / 'training_design' / relative
        check_file(plan, files[relative])
        cases = unique(read_artifact('CASES.jsonl'), 'group_id', 16)
        groups = unique(read_artifact('GROUPS.jsonl'), 'group_id', 16)
        draws = unique(read_artifact('RAW.jsonl'), 'request_id', 128)
        scores = unique(read_artifact('SCORES.jsonl'), 'request_id', 128)
        traces = unique(read_artifact('TRACES.jsonl'), 'row_id', 128)
        source = defaultdict(Counter)
        totals = Counter()
        planned = unique(read_rows(plan), 'slot', 16)
        for i in range(16):
            g = planned[i]
            g['image_file'] = str(OLD / g['image_file'])
            gid = g['group_id']
            require(g == cases.pop(gid), f'case differs from freeze {gid}')
            targets = check_case(g, OLD)
            if arm in ('M50', 'MZERO_L', 'C100'):
                require((targets['chart'] != targets.get('list', targets.get('report'))) == g['planned_conflict'],
                        f'disagreement flag {gid}')
            ids = [gid + f'/d{j:02d}' for j in range(8)]
            stats = groups.pop(gid)
            context = {k: g[k] for k in ('task', 'parent', 'arm', 'step', 'replicate', 'train_seed',
                                         'group_id', 'authority', 'input_id', 'case_id', 'root_id', 'group_seed')}
            match(stats, dict(context, slot=i, request_ids=ids, draw_seeds=g['draw_seeds'],
                              policy_sha256=policy, reference_sha256=ref, sequence_denominator=128), gid)
            require(ids == g['request_ids'], f'bad request set {gid}')
            for j, rid in enumerate(ids):
                raw, score, trace = draws.pop(rid), scores.pop(rid), traces.pop(rid)
                match(raw, dict(context, group_size=8, group_row_index=j, draw=j, J=score['J']), rid)
                match(trace, dict(qid=g['root_id'], tokens=raw['tokens'], sampler_logprobs=raw['sampler_logprobs']), rid)
                rescore(raw, score, g, policy, ref, g['draw_seeds'][j], rid)
                require(all(stats[k][j] == score[k] for k in ('J', 'c_strict', 'c_known')), f'GROUPS {rid}')
                totals.update(n=1, target_correct=score['c_strict'], J_hits=score['J'],
                              target_unknown=int(not score['c_known']))
                if g['planned_conflict'] and arm in ('M50', 'MZERO_L', 'C100'):
                    source['C' if g['authority'] == 'chart' else 'X'][score['source_class']] += 1
        batches.append(dict(task=task[0], base=parent, arm=arm, batch=step, updates_before_sample=step-1, **totals))
        for auth, counts in source.items():
            n, c, x = sum(counts.values()), counts['chart'], counts['list'] + counts['report']
            sources.append(dict(task=task[0], base=parent, arm=arm, auth=auth, batch=step,
                                n=n, C_source=c, X_source=x, remainder=n-c-x))
        policy = m['policy_sha256']
    return dict(cell=cell, sha256=previous, batches=batches, sources=sources)


@lru_cache(maxsize=1)
def eval_cases():
    return {(r['root_id'], r['view']): r['materialized'] for r in read_rows(DESIGN / 'cases.jsonl')}


def durable(path, expected):
    """A failed attempt may end with an uncommitted fragment, covered by the file digest."""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for line in stream:
            digest.update(line)
            if line.endswith(b'\n'):
                yield json.loads(line)
    require(digest.hexdigest() == expected, f'changed attempt {path}')


def evaluation_endpoint(ep):
    task, parent, step, arm = (ep[k] for k in ('task', 'parent', 'step', 'arm'))
    cell = f"{task}/{parent}/r{ep['replicate']}/{arm}"
    folder = OLD / 'evaluation' / cell / f'{step:02d}'
    receipt = load_json(folder / 'RECEIPT.json')
    policy, state = POLICY[parent], sha(OLD / 'resolved_bindings.json')
    if step:
        marker = load_json(OLD / 'paths' / cell / f'step-{step:03d}/COMMIT.json')
        policy, state = marker['policy_sha256'], marker['state_sha256']
    ident = dict(ep, design_sha256=sha(DESIGN / 'FREEZE.json'), state_binding=state)
    require(receipt['endpoint'] == ident, f'endpoint identity {folder}')
    allowed = unique(evaluation.request_subset(DESIGN, task, step, arm), 'request_key', receipt['count'])
    ref = bindings()['starts'][parent]['reference_sha256']
    panels, residual = Counter(), []
    roots = defaultdict(dict)
    for name, digest in receipt['attempts'].items():
        require(name == Path(name).name and name.startswith('attempt-'), f'attempt path {name}')
        for row in durable(folder / name, digest):
            req, raw, score = row['request'], row['raw'], row['score']
            key = req['request_key']
            rid = f'EVAL/{cell}/{step:02d}/{key}'
            require(row['endpoint'] == ident and req == allowed.pop(key) and raw['request_id'] == rid, rid)
            pair = req['root_id'], req['view']
            item = eval_cases()[pair]
            require(req['authority'] == item['authority'] and raw['group_seed'] == req['seed'], rid)
            rescore(raw, score, item, policy, ref, req['seed'], rid)
            panel, auth, draw = req['panel'], req['authority'], req['draw']
            panels[panel] += 1
            if panel in ('AUTH_MAIN', 'RETENTION'):
                roots[panel, req['stratum'], req['root_id']][auth, draw] = (
                    score['c_strict'], int(all(score[k] == 1 for k in 'SBA')))
            if (task, arm, panel, auth) == ('B_VALUES', 'MZERO_L', 'AUTH_MAIN', 'report'):
                t = item['private_case']['task']
                names = t['query']['selected_categories']
                residual.append(dict(parent=parent, root=req['root_id'], draw=draw, request_id=rid,
                                     structure=req['stratum'], k=len(names), delta_sign=t['delta_sign'],
                                     labels=json.dumps(names), positions=json.dumps([t['world']['categories'].index(c)
                                                                                     for c in names]),
                                     source=score['source_class'], target=score['c_strict'], J_eval=score['J_eval'],
                                     truth=score['certificate_truth'], sufficient=score['certificate_sufficient'],
                                     valid=score['json_valid'], known=score['c_known'], finish=raw['finish_reason']))
    require(not allowed, f'missing requests {folder}')
    metrics = []
    for (panel, st, root), values in roots.items():
        record = dict(ep, panel=panel, stratum=st, root_id=root)
        if panel == 'AUTH_MAIN':
            record.update(main_root(values, 'list' if task == 'A_TIES' else 'report'))
        else:
            record.update(retention_SBA=sum(v[1] for v in values.values()) / len(values))
        metrics.append(record)
    return dict(cell=f'{cell}/{step:02d}', sha256=sha(folder / 'RECEIPT.json'), panels=panels,
                metrics=metrics, residual=residual)


def main_root(values, other):
    require(len(values) == 8, 'incomplete AUTH_MAIN')
    chart, alternate = ([values[a, d] for d in range(4)] for a in ['chart', other])
    c, x = [sum(v[0] for v in side) / 4 for side in [chart, alternate]]
    s, t = [sum(v[1] for v in side) / 4 for side in [chart, alternate]]
    states = Counter(2*a[0]+b[0] for a, b in zip(chart, alternate, strict=True))
    return dict(chart=c, alternate=x, Q_ind=c*x, Q_SBA=s*t, Q_pair=states[3]/4,
                N00=states[0], N01=states[1], N10=states[2], N11=states[3])


def fixed_a(parent):
    ref = load_json(OLD / 'DESIGN_FREEZE.json')['probe_manifest']
    panel = {(r['root_id'], r['authority']): r for r in read_rows(Path(ref['path']))
             if r['split'] == 'PROBE_CONFIRM' and r['free_rank'] < 8}
    require(len(panel) == 64, 'natural PROBE_FREE roots')
    summaries = []
    for arm, step in [('START', 0)] + [(a, s) for a in ('C100', 'M50', 'MZERO_L') for s in (2, 8, 16, 24)]:
        cell = f'A_TIES/{parent}/r1/{arm}'
        job = 'probe/new/' + (f'{cell}/{step:02d}' if step else f'{parent}/START')
        receipt = load_json(OLD / 'mechanism' / job / 'RECEIPT.json')
        policy = (load_json(OLD / 'paths' / cell / f'step-{step:03d}/COMMIT.json')['policy_sha256']
                  if step else POLICY[parent])
        match(receipt['endpoint'], dict(policy=policy, panel_sha=ref['sha256'], design_sha=FREEZE), job)
        evidence = Path(receipt['metrics_path'])
        check_file(evidence, receipt['metrics_sha256'])
        results = {}
        for row in load_json(evidence):
            key = root, auth = row['root_id'], row['authority']
            if key not in panel:
                continue
            require(key not in results, job + ' duplicate natural response')
            natural, = [r for r in row['behavior'] if r['mode'] == 'natural']
            path = Path(natural['path'])
            check_file(path, natural['sha256'])
            capture = load_json(path)
            s = seed('A_TIES', 'PROBE_FREE', root, auth, 'natural', 0)
            item = panel[key]
            match(capture['identity'], dict(receipt['endpoint'], root=root, authority=auth, seed=s,
                  mode='natural', input_id=item['input_id'], split='PROBE_CONFIRM'), path)
            score = capture['result']['score']
            public = item['public']
            image(Path(public['image_file']), public['image_sha256'])
            rescore(capture['result']['raw'], score, dict(public, private_case=item['private_case']),
                    policy, bindings()['starts'][parent]['reference_sha256'], s, path)
            results[key] = score['source_class'], score['c_strict']
        require(results.keys() == panel.keys(), job + ' incomplete PROBE_FREE')
        roots = {r for r, _ in results}
        if not step:
            initial = {r for r in roots if results[r, 'list'][0] == 'list'}
        row = dict(base=parent, arm=arm, step=step, n_roots=len(roots), X_initial_X_n=len(initial),
                   X_initial_X_now_C=sum(results[r, 'list'][0] == 'chart' for r in initial),
                   evidence_both=sum(results[r, 'chart'][0] == 'chart' and results[r, 'list'][0] == 'list'
                                     for r in roots),
                   selected_both=sum(results[r, 'chart'][1] * results[r, 'list'][1] for r in roots))
        for side, auth in zip('CX', ('chart', 'list')):
            counts = Counter(results[r, auth][0] for r in roots)
            row[f'selected_{side}_correct'] = sum(results[r, auth][1] for r in roots)
            for name, label in [('chart','C'), ('list','X'), ('other','other'), ('unknown','unknown')]:
                row[f'{side}_auth_{label}'] = counts[name]
        summaries.append(row)
    return summaries


def compare(name, keys, rows):
    """Reconcile full integer cells or the rounded interval endpoints from the supplied report."""
    def key(row):
        return tuple(str(row[k]) for k in keys.split())

    expected = single_results.read_csv(BASE / (name + '.csv'))
    actual = {key(r): r for r in rows}
    require(len(actual) == len(rows) == len(expected), f'{name}: row count {len(actual)} vs {len(expected)}')
    delta = []
    for r in expected:
        observed = actual.pop(key(r))
        for field, value in r.items():
            if not value or field in ('line', 'strata_line') or field in keys.split():
                continue
            if abs(float(observed[field]) - float(value)) > (0.005000001 if field.startswith('reported_') else 1e-7):
                delta.append(dict(key=key(r), field=field, expected=value, observed=observed[field]))
    if delta:
        save_json(OUT / (name + '_diff.json'), delta)
        raise ValueError(f'{len(delta)} differences in {name}: {delta[0]}')
    analysis.write_csv(OUT / (name + '.csv'), rows)


def aggregate(training_rows, evaluations, fixed):
    compare('fixed_A', 'base arm step', fixed)
    compare('train_by_batch', 'task base arm batch', [r for p in training_rows for r in p['batches']])
    by_step, by_window = defaultdict(Counter), defaultdict(Counter)
    for p in training_rows:
        for r in p['sources']:
            keys = r['task'], r['arm'], r['auth']
            step = r['batch']
            vals = {k: r[k] for k in ('n', 'C_source', 'X_source', 'remainder')}
            by_step[keys + (step,)].update(vals)
            by_window[keys + (r['base'], (step-1)//8)].update(vals)
    compare('source_by_batch', 'task arm auth batch base',
            [dict(task=t, arm=a, auth=u, batch=s, base='b0+b1', updates_before_sample=s-1, **v,
                  C_source_pct=100*v['C_source']/v['n'], X_source_pct=100*v['X_source']/v['n'])
             for (t,a,u,s), v in sorted(by_step.items())])
    compare('source_windows', 'task arm auth base first_batch',
            [dict(task=t, arm=a, auth=u, base=b, first_batch=w*8+1, last_batch=w*8+8, **v)
             for (t,a,u,b,w), v in sorted(by_window.items())])
    metrics = [r for e in evaluations for r in e['metrics']]
    totals = defaultdict(Counter)
    for r in metrics:
        if r['panel'] == 'AUTH_MAIN':
            tally = totals[r['task'][0], r['parent'], r['arm'], r['step']]
            tally.update({k:r[k] for k in ('chart','alternate','Q_ind','Q_SBA','Q_pair','N00','N01','N10','N11')})
            tally.update(n_roots=1)
    endpoints = []
    for (t,b,a,s), v in sorted(totals.items()):
        c, x = [100*v[k]/256 for k in ('chart', 'alternate')]
        endpoints.append(dict(task=t, base=b, arm=a, step=s, n_roots=v['n_roots'], draws_per_side=4,
                              n_per_side=1024, C_correct=v['chart']*4, X_correct=v['alternate']*4,
                              C_pct=c, X_pct=x, acc_diff_pp=c-x, acc_sum_minus_100_pp=c+x-100,
                              Q_ind_num_4096=v['Q_ind']*16, Q_ind_pct=100*v['Q_ind']/256,
                              Q_SBA_num_4096=v['Q_SBA']*16, Q_SBA_pct=100*v['Q_SBA']/256,
                              Q_pair_pct=100*v['Q_pair']/256, **{k:v[k] for k in ('N00','N01','N10','N11')}))
    compare('main_endpoints', 'task base arm step', endpoints)
    compare('main_contrasts', 'task metric left right base',
            [dict(task=r['task'][0], metric='C_pct' if r['metric']=='chart' else 'Q_ind_pct',
                  left=r['left'], right=r['right'], base=r['parent'].replace('equal_parents','equal'),
                  delta_pp=r['difference']*100, reported_lo95=r['ci95_low']*100, reported_hi95=r['ci95_high']*100,
                  reported_lo99=r['ci99_low']*100, reported_hi99=r['ci99_high']*100)
             for r in single_results.fixed_contrasts(metrics) if r['registered']])
    residual = [r for e in evaluations for r in e['residual']]
    require(len(residual) == 2048, 'B residual denominator')
    analysis.write_csv(OUT / 'B_residual.csv', residual)
    roots = defaultdict(Counter)
    for row in residual:
        roots[row['parent'], row['root']].update(hits=row['target'], mixed=int(row['source']=='mixed'), n=1)
    require(len(roots) == 512 and all(v['n']==4 for v in roots.values()), 'residual roots')
    analysis.write_csv(OUT / 'B_residual_roots.csv',
                       [dict(parent=b, root=r, **v) for (b,r),v in sorted(roots.items())])


def audit():
    check_file(OLD / 'DESIGN_FREEZE.json', FREEZE)
    frozen = activation.verify_run(OLD)
    require(Path(frozen['bundle']) == BUNDLE and frozen['start_mode'] == 'CANONICAL_R24', 'old design binding')
    require(bindings()['snapshot'] == SNAPSHOT and Path(bindings()['base_model']).name == SNAPSHOT, 'model snapshot')
    for b, policy in POLICY.items():
        start = bindings()['starts'][b]
        require(start['policy_sha256'] == policy and f'/{b}-11031-R/' in start['checkpoint'], 'wrong parent')
    for field in ('training_manifest','probe_manifest'):
        check_file(Path(frozen[field]['path']), frozen[field]['sha256'])
    require(load_json(DESIGN / 'FREEZE.json') == frozen['evaluation_manifest'], 'old evaluation design')
    for name, digest in frozen['evaluation_manifest']['files'].items():
        check_file(DESIGN / name, digest)
    archive = HIST / 'SINGLE_SEED_RESULTS.zip'
    if archive.exists():
        require(archive.stat().st_size == 175301165 and Path(str(archive)+'.sha256').read_text().split()[0]==ARCHIVE,
                'unexpected results manifest')
    # The production Linux worker pool inherits this read-only index via copy-on-write.
    for item in eval_cases().values():
        check_case(item, DESIGN)
    matrix = single_results.selected_matrix(BUNDLE)
    receipts = load_json(HIST / 'EVALUATION_ANALYSIS.json')['source_endpoints']
    receipt_map = {f"{r['task']}/{r['parent']}/r{r['replicate']}/{r['arm']}/{r['step']:02d}":r for r in receipts}
    training_rows, evaluations, fixed, checks = [], [], [], []
    workers = max(1, min(16, int(os.environ.get('SLURM_CPUS_PER_TASK', '2'))))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {}
        for kind, operation, units in [('fixed', fixed_a, POLICY), ('train', training_path, matrix),
                                       ('evaluation', evaluation_endpoint, single_results.endpoints(matrix))]:
            for unit in units:
                futures[pool.submit(operation, unit)] = (kind, unit)
        for f in as_completed(futures):
            kind, unit = futures[f]
            try:
                val = f.result()
            except Exception as exc:
                for pending in futures:
                    pending.cancel()
                raise ValueError(f'{kind} {unit}: {exc}') from exc
            if kind == 'fixed':
                fixed.extend(val)
                cell, n, digest = unit, len(val)*64, object_sha(val)
            else:
                cell, digest = val['cell'], val['sha256']
                if kind == 'train':
                    training_rows.append(val)
                    n = sum(r['n'] for r in val['batches'])
                else:
                    evaluations.append(val)
                    n = sum(val['panels'].values())
                    match(receipt_map.pop(cell), dict(count=n, receipt_sha256=digest), cell)
            checks.append(dict(kind=kind, cell=cell, answers=n, sha256=digest, status='PASS'))
            print('P0', kind, cell, n, flush=True)
    require(not receipt_map and len(evaluations)==68 and len(training_rows)==16, 'coverage')
    panels = Counter()
    for e in evaluations:
        panels.update(e['panels'])
    require(sum(panels.values()) == 91264 and panels['AUTH_MAIN'] == 40960, 'behavior denominator')
    aggregate(sorted(training_rows,key=lambda r:r['cell']), sorted(evaluations,key=lambda r:r['cell']),
              sorted(fixed,key=lambda r:(r['base'],r['arm'],r['step'])))
    analysis.write_csv(RUN / 'asset_checks.csv', sorted(checks,key=lambda r:(r['kind'],r['cell'])))
    result = dict(status='PASS', design=FREEZE, snapshot=SNAPSHOT, parents=POLICY, train_steps=384,
                  train_groups=6144, train_answers=49152, eval_endpoints=68, behavior=sum(panels.values()),
                  panels=panels, main_endpoints=20, fixed_A_responses=len(fixed)*64, registered_contrasts=5,
                  bootstrap_draws=10000, intervals_recomputed=True, training_and_behavior_rescored=True,
                  asset_checks_sha256=sha(RUN / 'asset_checks.csv'),
                  baseline_digests={f.name:sha(OUT / f.name) for f in BASE.glob('*.csv')})
    save_json(RUN / 'ASSET_AUDIT.json', result)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        audit()
    except Exception:
        save_json(OUT / 'DIFF.json', dict(status='FAILED', traceback=traceback.format_exc()))
        raise
