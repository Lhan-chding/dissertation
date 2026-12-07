"""Compute the registered paired endpoint contrasts after all formal paths finish."""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from collections import Counter, defaultdict
from decimal import Decimal
from fractions import Fraction
from itertools import product
from pathlib import Path

from .evaluation import queue_entries, read_rows, request_subset, _atomic_json
from .evaluation_panels import TASKS, bundled, encode, sha

CONTRASTS=(
    ('A_TIES','AUTH_MAIN','chart','C100','PLACEBO'),
    ('A_TIES','AUTH_MAIN','Q_ind','M50','C100'),
    ('A_TIES','AUTH_MAIN','Q_ind','M50','MZERO_L'),
    ('B_VALUES','AUTH_MAIN','Q_ind','M50','C100'),
    ('B_VALUES','AUTH_MAIN','Q_ind','M50','MZERO_L'),
)
mean=statistics.mean


def write_csv(path,rows):
    rows=list(rows)
    if not rows:
        raise ValueError('Empty result table: '+str(path))
    columns=list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def fields(row):
    req,raw,score=row['request'],row['raw'],row['score']
    result={k:int(score.get(k)==1) for k in ('A','S','B','J_train','J_eval','c_known','c_strict')}
    result['SBA']=result['A']*result['S']*result['B']
    result['tokens']=raw['completion_token_count']
    result['finish']=raw['finish_reason']
    result['behavior']=score.get('behavior_class','unclassified')
    if req['panel']=='SWAPS':
        # Unknown/invalid observations retain their assigned edge denominator.
        result['observed_target']=result['observed_answer']=None
        if score['c_known'] and score['json_valid']:
            try:
                obj=json.loads(raw['full_text'],parse_float=Decimal)
                if req['task']=='A_TIES':
                    observed=obj['selected']
                    if len(set(observed))==len(observed):
                        result['observed_target']=tuple(sorted(observed))
                else:
                    bs=obj['bindings']
                    if len({b['category'] for b in bs})==len(bs):
                        result['observed_target']=tuple(sorted((b['category'],str(Fraction(b['operand']))) for b in bs))
                result['observed_answer']=str(Fraction(obj['answer']))
            except (KeyError,ValueError,TypeError,ArithmeticError):
                pass
    if req['panel']=='PROTOCOL':
        expected=['evidence','selected','bindings','aggregate','answer']
        if req['view'].startswith('selected_first'):
            expected=['selected','bindings','evidence','aggregate','answer']
        try:
            obj=json.loads(raw['full_text'])
        except (ValueError,RecursionError):
            obj=None
        result['order_ok']=int(bool(score.get('json_valid')) and isinstance(obj,dict) and list(obj)==expected)
    return result


def read_endpoint(folder,design):
    receipt=json.loads((folder/'RECEIPT.json').read_text())
    ident=receipt['endpoint']
    allowed={r['request_key']:r for r in request_subset(design,ident['task'],ident['step'],ident['arm'])}
    seen=set()
    for name,digest in receipt['attempts'].items():
        source=folder/name
        if sha(source)!=digest:
            raise ValueError('Changed evaluation attempt: '+str(source))
        with source.open('rb') as stream:
            for line in stream:
                if not line.endswith(b'\n'):
                    break
                row=json.loads(line)
                req=row['request']
                key=req['request_key']
                if key in seen or allowed.get(key)!=req or row['endpoint']!=ident:
                    raise ValueError('Invalid evaluation row: '+key)
                seen.add(key)
                yield req,fields(row)
    if len(seen)!=receipt['count'] or seen!=set(allowed):
        raise ValueError('Incomplete endpoint: '+str(folder))


def summarize_endpoint(folder,design):
    ep=json.loads((folder/'RECEIPT.json').read_text())['endpoint']
    base={k:ep[k] for k in ('task','parent','replicate','arm','step')}
    grouped=defaultdict(list)
    roots=defaultdict(lambda:defaultdict(dict))
    for req,score in read_endpoint(folder,design):
        panel,view,st,rid,draw=(req[k] for k in ('panel','view','stratum','root_id','draw'))
        grouped[panel,view,st].append(score)
        roots[panel,st,rid][view][draw]=score
    summaries=[]
    for (panel,view,stratum),rows in sorted(grouped.items()):
        nums={k:mean(r[k] for r in rows) for k in rows[0] if k not in ('finish','behavior','observed_target','observed_answer')}
        summaries.append(dict(base,panel=panel,view=view,stratum=stratum,denominator=len(rows),
            unknown=sum(1-r['c_known'] for r in rows),**nums,
            finish_counts=encode(Counter(r['finish'] for r in rows)),
            behavior_counts=encode(Counter(r['behavior'] for r in rows))))
    joint=[]
    draw_states=[]
    alt='list' if ep['task']=='A_TIES' else 'report'
    for (panel,st,rid),views in sorted(roots.items()):
        common=dict(base,panel=panel,stratum=st,root_id=rid)
        if panel=='SWAPS':
            if ep['task']=='A_TIES':
                edges=[]
                for auth in ('chart','list'):
                    for fixed in range(2):
                        edges.extend([(f'p0l{fixed}_{auth}',f'p1l{fixed}_{auth}',auth=='chart'),
                                      (f'p{fixed}l0_{auth}',f'p{fixed}l1_{auth}',auth=='list')])
            else:
                edges=[(f'baseline_{auth}',f'{change}_{auth}',change==auth+'_beta')
                       for auth,change in product(('chart','report'),('chart_beta','report_beta','nuisance'))]
            for before,after,relevant in edges:
                a,b=views[before],views[after]
                if a.keys()!=b.keys():
                    raise ValueError('Counterfactual draws are unpaired')
                row=dict(common,before=before,after=after,intervention_relevant=int(relevant),draws=len(a))
                for field in ('observed_target','observed_answer'):
                    pairs=[(a[d][field], b[d][field]) for d in sorted(a)]
                    known=[(v,w) for v,w in pairs if v is not None and w is not None]
                    row[field+'_known']=len(known)
                    row[field+'_expected_relation']=sum(((v!=w)==relevant) for v,w in known)/len(a)
                row['both_target_correct']=mean(a[d]['c_strict']*b[d]['c_strict'] for d in a)
                joint.append(row)
            all_success=[int(all(v[d]['c_strict'] for v in views.values())) for d in range(2)]
            joint.append(dict(common,all_eight_target_correct=mean(all_success),draws=len(all_success)))
            continue
        if panel=='RETENTION':
            rows=list(views['chart_no_ties'].values())
            joint.append(dict(common,retention_SBA=mean(r['SBA'] for r in rows),
                              retention_A=mean(r['A'] for r in rows),retention_S=mean(r['S'] for r in rows)))
            continue
        if panel=='TRANSFER':
            other='report' if alt=='list' else 'list'
        else:
            other=alt
        if set(views)!={'chart',other}:
            continue
        chart,alternate=views['chart'],views[other]
        if chart.keys()!=alternate.keys():
            raise ValueError('Unpaired view/draw for '+rid)
        cp,ap=[mean(v[d]['c_strict'] for d in v) for v in (chart,alternate)]
        states=[]
        for d in sorted(chart):
            state=2*chart[d]['c_strict']+alternate[d]['c_strict']
            states.append(state)
            draw_states.append(dict(common,draw=d,state=state))
        joint.append(dict(common,chart=cp,alternate=ap,balanced=(cp+ap)/2,Q_ind=cp*ap,
                          Q_pair=states.count(3)/len(states),
                          Q_SBA=mean(v['SBA'] for v in chart.values())*mean(v['SBA'] for v in alternate.values()),
                          both_draws=states.count(3),chart_only_draws=states.count(2),
                          alternate_only_draws=states.count(1),neither_draws=states.count(0),draws=len(states)))
    return summaries,joint,draw_states


def seal(bundle,run):
    matrix=json.loads((bundle/'config/run_matrix.json').read_text())
    final=[]
    for item in matrix:
        p=run/'paths'/item['task']/item['parent']/f"r{item['replicate']}"/item['arm']/'step-024/COMMIT.json'
        marker=json.loads(p.read_text())
        if marker.get('step')!=24 or len(marker.get('policy_sha256',''))!=64:
            raise ValueError('Missing terminal commit '+str(p))
        final.append(marker)
    if len(final)!=48:
        raise ValueError('Expected 48 terminal policies before reading main performance')
    return matrix


def paired_contrasts(bundle,matrix,roots):
    stats=bundled(bundle/'tools','paired_statistics')
    lookup={(r['task'],r['panel'],r['parent'],r['replicate'],r['arm'],r['root_id']):r
            for r in roots if r['step'] in (0,24)}
    comparisons=list(CONTRASTS)
    for t in TASKS:
        comparisons.append((t,'AUTH_MAIN','chart','M50','C100'))
        comparisons.append((t,'RETENTION','retention_SBA','M50','C100'))
        for arm in sorted({m['arm'] for m in matrix if m['task']==t}):
            comparisons.append((t,'RETENTION','retention_SBA',arm,'START'))
    for ci,(task,panel,metric,left,right) in enumerate(comparisons):
        records=[]
        for m in matrix:
            if m['task']!=task or m['arm']!=left:
                continue
            prefix=task,panel,m['parent'],m['replicate'],left
            for key,r in lookup.items():
                if key[:5]!=prefix:
                    continue
                rr=lookup[task,panel,m['parent'],0 if right=='START' else m['replicate'],right,key[-1]]
                records.append(dict(parent=m['parent'],train_seed=m['train_seed'],stratum=r['stratum'],
                                    root_id=r['root_id'],difference=r[metric]-rr[metric]))
        if len(records)!=(256 if panel=='AUTH_MAIN' else 128)*6:
            raise ValueError('Incomplete registered contrast')
        result=stats.summarize(records)
        label=dict(task=task,panel=panel,metric=metric,left=left,right=right,
                   contrast_id=ci+1,registered_primary_method=(ci==1))
        parents=defaultdict(list)
        for r in result['per_training_path']:
            parents[r['parent']].append(r['difference'])
        result['parent_summaries']={k:dict(mean=mean(v),sd=statistics.stdev(v)) for k,v in parents.items()}
        yield label,result


def plot(contrasts,folder):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,4.4),layout='constrained')
    for y,row in enumerate(contrasts[:5]):
        low,high=row['CI95_seed_low'],row['CI95_seed_high']
        ax.plot([low*100,high*100],[y,y],color='#576579')
        ax.scatter(100*row['difference'],y,color='#0d5d6a')
    ax.set_yticks(range(5),[f"{r['task'][0]}  {r['metric']}  {r['left']} − {r['right']}" for r in contrasts[:5]])
    ax.invert_yaxis()
    ax.axvline(0,color='#888',lw=.8)
    ax.set_xlabel('Paired difference (percentage points), seed and root 95% interval')
    for suffix in ('png','pdf'):
        fig.savefig(folder/f'paired_contrasts.{suffix}',dpi=180)
    plt.close(fig)


def analyze(bundle,run):
    matrix=seal(bundle,run)
    design=run/'evaluation/freeze'
    out=run/'analysis'
    out.mkdir(exist_ok=True)
    summaries,roots,states=[],[],[]
    entries=queue_entries(bundle,run,run/'resolved_bindings.json')
    for entry in entries:
        folder=Path(entry['receipt']).parent
        a,b,c=summarize_endpoint(folder,design)
        summaries.extend(a); roots.extend(b); states.extend(c)
    write_csv(out/'endpoint_panels.csv',summaries)
    write_csv(out/'root_metrics.csv',roots)
    write_csv(out/'paired_states.csv',states)
    st_lookup={(r['task'],r['parent'],r['replicate'],r['arm'],r['root_id'],r['draw']):r['state']
               for r in states if r['panel']=='AUTH_MAIN' and r['step']==24}
    transitions=Counter()
    for (task,parent,rep,arm,rid,d),after in st_lookup.items():
        pairs=[pair for pair in CONTRASTS if (pair[0],pair[3])==(task,arm)]
        for _,_,_,_,right in pairs:
            before=st_lookup[(task,parent,rep,right,rid,d)]
            transitions[(task,parent,rep,arm,right,before,after)]+=1
    write_csv(out/'joint_transitions.csv',[dict(task=k[0],parent=k[1],replicate=k[2],left=k[3],right=k[4],
              right_state=k[5],left_state=k[6],draws=v) for k,v in sorted(transitions.items())])
    contrasts=[]
    estimates=[]
    for label,result in paired_contrasts(bundle,matrix,roots):
        estimates.append(dict(label,**result))
        bounds=result['seed_and_root']['CI95']
        contrasts.append(dict(label,difference=result['mean_difference'], CI95_seed_low=bounds[0],
                    CI95_seed_high=bounds[1],CI95_root=encode(result['conditional_fixed_paths']['CI95']),
                    CI99_seed=encode(result['seed_and_root']['CI99_sensitivity'])))
    write_csv(out/'contrasts.csv',contrasts)
    _atomic_json(out/'paired_bootstrap.json',estimates)
    plot(contrasts,out)
    _atomic_json(out/'EVALUATION_ANALYSIS.json',dict(status='COMPLETE_EVALUATION_ANALYSIS',
                 endpoints=len(entries),formal_paths=len(matrix),registered_comparisons=5,
                 comparisons_with_secondary=len(contrasts)))
    return contrasts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path,required=True)
    p.add_argument('--run',type=Path,required=True)
    a=p.parse_args()
    analyze(a.bundle,a.run)


if __name__=='__main__':
    main()
