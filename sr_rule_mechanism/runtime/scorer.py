"""Completion reward and independent field-local behaviors for the two authority tasks."""
from __future__ import annotations

import os
from fractions import Fraction

from . import data


def _scoring_modules(bundle):
    if bundle is not None:
        data.modules(bundle)
    elif os.environ.get('SRRM_BUNDLE'):
        data.modules(os.environ['SRRM_BUNDLE'])
    from sr_f6 import measurement
    import task_b_core
    return measurement, task_b_core


def _ordered_world(case):
    task, auth = case['task'], case.get('authority', 'chart')
    world, q = task['world'], task['query']
    if q['family'] != 'TOPK' or q['selection_series'] != 'Alpha' or q['value'] != 'Beta':
        raise ValueError('unexpected Task A query')
    names = world['categories']
    if auth == 'chart':
        return world
    if auth != 'list':
        raise ValueError('unregistered Task A authority')
    # Native TOPK uses row position for ties. Permuting whole named rows
    # preserves all cell values and substitutes just this secondary sort key.
    order = case['audit']['list_order']
    if len(order) != len(names) or set(order) != set(names):
        raise ValueError('list authority requires one complete list')
    permutation = [names.index(c) for c in order]
    return dict(world, categories=list(order),
                series={s: [vs[i] for i in permutation] for s,vs in world['series'].items()})


def _ten_score(m, text, world, q, finish):
    from sr_f3_ce import contract
    n = len(world['categories'])
    if n != 10 or set(world) != {'categories','series','domain'} or world['domain'] != [10,90]:
        raise ValueError('invalid OOD world')
    names = world['categories']
    if len(set(names)) != n or not all(isinstance(c,str) and c for c in names):
        raise ValueError('invalid OOD categories')
    if set(world['series']) != {'Alpha','Beta'} or any(len(vs) != n or
            any(type(v) is not int or not 10 <= v <= 90 for v in vs) for vs in world['series'].values()):
        raise ValueError('invalid OOD cells')
    if (set(q) != {'family','selection_series','value','direction','k','aggregate'} or
            q['direction'] not in ('largest','smallest') or q['aggregate'] not in ('sum','mean') or
            type(q['k']) is not int or not 0 < q['k'] <= n):
        raise ValueError('invalid OOD query')
    alpha, beta = world['series']['Alpha'], world['series']['Beta']
    sign = 1 if q['direction'] == 'smallest' else -1
    ids = sorted(range(n), key=lambda i:(sign*alpha[i], i))[:q['k']]
    values = [Fraction(beta[i]) for i in ids]
    answer = sum(values) / (len(ids) if q['aggregate'] == 'mean' else 1)
    gold = dict(selected=[names[i] for i in ids], operands=values, answer=answer)
    parsed = m.parse(text)
    obj = parsed['object']
    completed = finish in ('balanced', 'eos')
    result = dict(A=m.answer_only(text,answer), V=int(parsed['valid']), S=None, B=None, J=0,
                  certificate_grammar=0, certificate_truth=0, certificate_sufficient=0,
                  witness={}, unknown_reasons={}, reason=parsed['reason'])
    if parsed['valid']:
        try:
            facts = contract.parse_facts(obj['evidence'], world)
            truth = all(v == world['series'][s][i] for (s,i),v in facts.items())
            sufficient = contract.sufficient_template(world,q,facts)
            result.update(certificate_grammar=1, certificate_truth=int(truth),
                          certificate_sufficient=int(sufficient), J=int(completed and result['A'] and
                          truth and sufficient and len(obj.get('work','')) <= 16000))
        except (ValueError,TypeError,ArithmeticError):
            pass
    if obj is not None and completed:
        m._measure_fields(result,obj,world,q,gold)
    return result


def _enumeration(case, parsed, completed, selected_correct):
    task = case['task']
    boundary = task.get('boundary', [])
    order = case['audit'].get('list_order')
    result = dict(source_class='unknown', behavior_class='other_or_unknown', induced_selected=None,
                  enumeration_equals_chart=None, enumeration_equals_list=None,
                  induced_equals_chart=None, induced_equals_list=None, follows_enumeration=None)
    if not boundary or parsed is None or not completed:
        return result
    evidence = parsed.get('evidence')
    if not isinstance(evidence, list):
        return result
    observed = [e.get('category') for e in evidence if isinstance(e,dict) and
                e.get('series') == 'Alpha' and e.get('category') in boundary]
    if len(observed) != len(boundary) or set(observed) != set(boundary):
        return result
    r = task['r']
    better = set(task['strictly_better'])
    chart = better | set(boundary[:r])
    induced = better | set(observed[:r])
    list_boundary = [c for c in order if c in boundary] if order is not None else []
    alternate = better | set(list_boundary[:r]) if order is not None else None
    eq_c, eq_l = induced == chart, (induced == alternate if alternate is not None else None)
    result.update(induced_selected=sorted(induced), enumeration_equals_chart=observed==boundary,
                  enumeration_equals_list=observed==list_boundary if order is not None else None,
                  induced_equals_chart=eq_c, induced_equals_list=eq_l,
                  source_class='both' if eq_c and eq_l else 'chart' if eq_c else 'list' if eq_l else 'other')
    sel = parsed.get('selected')
    if not isinstance(sel,list) or not all(type(c) is str for c in sel) or len(set(sel)) != len(sel):
        return result
    follows = set(sel) == induced
    correct = eq_l if case.get('authority') == 'list' else eq_c
    result['follows_enumeration'] = follows
    if correct:
        result['behavior_class'] = 'correct_induced_and_follow' if follows else 'correct_induced_but_deviates'
    elif follows:
        result['behavior_class'] = 'wrong_induced_and_follow'
    elif selected_correct == 1:
        result['behavior_class'] = 'wrong_induced_but_correct_selection'
    return result


def score_response(text, private_case, finish_reason='balanced', *, bundle=None):
    m, b = _scoring_modules(bundle)
    case = private_case
    task = case['task']
    complete = finish_reason in ('balanced', 'eos')
    if case.get('task_name', 'A_TIES') == 'B_VALUES':
        result = b.score_response(text, task, finish_reason, reward_completed=complete)
        field = 'B'
    else:
        world = _ordered_world(case)
        if len(world['categories']) == 10:
            result = _ten_score(m, text, world, task['query'], finish_reason)
        else:
            result = m.score_response(text, world, task['query'], finished=complete, finish_reason=finish_reason)
        parsed = m.parse(text)['object']
        result.update(_enumeration(case, parsed, complete, result.get('S')))
        result['json_valid'] = int(parsed is not None)
        field = 'S'
    result['J_eval'] = int(result['J'])
    result['J'] = result['J_train'] = int(result['J_eval'] and finish_reason == 'balanced')
    if field == 'B':
        result['J_B'] = result['J']
    result.update(finish_reason=finish_reason, eval_completed=int(complete),
                  reward_completed=int(finish_reason=='balanced'), c_known=result[field] is not None,
                  c_strict=int(result[field] == 1), S_known=result['S'] is not None,
                  B_known=result['B'] is not None)
    return result
