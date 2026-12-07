"""Regenerate historical, training and evaluation figures from delivered source tables."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean


def records(path):
    with Path(path).open(newline='') as stream:
        yield from csv.DictReader(stream)


def render(bundle,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    arms=('ALIGN','PLACEBO','C100','M50','MZERO_L')
    colors=dict(zip(arms,('#777777','#a47638','#385b92','#167568','#ab4560')))

    def save(fig,name):
        for extension in ('png','pdf'):
            fig.savefig(out/f'{name}.{extension}',dpi=180,bbox_inches='tight')
        plt.close(fig)

    hist=bundle/'reference/historical_findings'
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    rows=[r for r in records(hist/'mechanism_plane_check.csv') if r['mode']=='strict']
    for parent in sorted({r['start'] for r in rows}):
        for arm in ('T0','T1'):
            values=sorted((int(r['step']),float(r['S_native'])/int(r['n_audit']))
                          for r in rows if r['start']==parent and r['arm'] in ('START',arm))
            if values:
                ax[0].plot(*zip(*values),marker='o',label=f'{parent}, {arm}')
    ax[0].set(xlabel='Optimizer update',ylabel='Strict selected-set accuracy',ylim=(0,1))
    ax[0].legend(fontsize='small')
    bars=[r for r in records(hist/'five_behavior_states_all_valid_choices.csv') if r['mode']=='strict']
    labels=['START','T0','T1']
    if any(sum(int(r['n']) for r in bars if r['arm']==arm)!=512 for arm in labels):
        raise ValueError('Historical joint states do not cover their assigned rows')
    bottom=[0.]*3
    for state in sorted({r['behavior_class'] for r in bars}):
        y=[sum(float(r['share_pct'])/100 for r in bars if r['arm']==arm and r['behavior_class']==state)
           for arm in labels]
        ax[1].bar(labels,y,bottom=bottom,label=state.replace('_',' '))
        bottom=[a+b for a,b in zip(bottom,y)]
    ax[1].set_ylabel('Fraction of assigned draws')
    ax[1].legend(fontsize='x-small',bbox_to_anchor=(1,1))
    save(fig,'01_historical_SATDOSE')

    fig,ax=plt.subplots(2,3,figsize=(12,6),layout='constrained')
    values=defaultdict(list)
    for row in records(out/'probe_metrics.csv'):
        tag=row['checkpoint'].split('/')
        if row['split']!='PROBE_CONFIRM' or tag[:2]!=['probe','new']:
            continue
        if len(tag)==4 and tag[-1]=='START':
            parent,rep,arm,step=tag[2],0,'START',0
        else:
            _,_,_,parent,rep,arm,step=tag
            step=int(step);rep=int(rep[1:])
        for metric in ('source_M','exec_M','placebo_M'):
            values[parent,rep,arm,step,row['authority'],metric].append(float(row[metric]))
    for j,metric in enumerate(('source_M','exec_M','placebo_M')):
        for i,auth in enumerate(('chart','list')):
            axis=ax[i,j]
            for arm in arms:
                for parent in ('b0','b1'):
                    for rep in (1,2,3):
                        y=[mean(values[parent,0,'START',0,auth,metric])]
                        y.extend(mean(values[parent,rep,arm,step,auth,metric]) for step in (2,8,16,24))
                        axis.plot([0,2,8,16,24],y,marker='.' if parent=='b0' else 'x',lw=.7,
                                  color=colors[arm],alpha=.65,label=arm if parent=='b0' and rep==1 else None)
            axis.set_title(f'{auth}   {metric}')
            axis.set_xlabel('Optimizer update')
            axis.set_ylabel('Candidate log odds (nats)')
    ax[0,0].legend(fontsize='x-small')
    save(fig,'02_source_and_execution')

    roots=list(records(out/'root_metrics.csv'))
    for task,title in [('A_TIES','04_task_A_coverage'),('B_VALUES','05_task_B_scope')]:
        fig,axes=plt.subplots(1,3,figsize=(12,3.7),layout='constrained')
        metrics=[('AUTH_MAIN','chart'),('AUTH_MAIN','alternate'),('AUTH_MAIN','Q_ind')] if task=='A_TIES' else [
            ('AUTH_MAIN','Q_ind'),('OOD_STRUCTURE','Q_ind'),('TRANSFER','Q_ind')]
        task_arms=arms if task=='A_TIES' else arms[2:]
        for ax,(panel,metric) in zip(axes,metrics):
            for i,arm in enumerate(task_arms):
                pts=defaultdict(list)
                for r in roots:
                    if (r['task'],r['arm'],r['step'],r['panel'])==(task,arm,'24',panel) and r.get(metric):
                        pts[r['parent'],r['replicate']].append(float(r[metric]))
                for (parent,rep),vals in sorted(pts.items()):
                    x=i+(-.15 if parent=='b0' else .07)+(int(rep)-1)*.035
                    ax.scatter(x,mean(vals),marker='o' if parent=='b0' else 'x',color=colors[arm])
            ax.set_xticks(range(len(task_arms)),task_arms,rotation=35,ha='right')
            ax.set(title=f'{panel} / {metric}',ylim=(-.035,1.035),ylabel='Mean over assigned roots')
        save(fig,title)

    fig,ax=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
    groups=defaultdict(list)
    for r in records(out/'training_dynamics.csv'):
        groups[r['task'],r['arm'],r['step']].append(float(r['d_effective']))
    for i,t in enumerate(('A_TIES','B_VALUES')):
        for arm in (arms if i==0 else arms[2:]):
            steps=range(1,25)
            ax[i].plot(steps,[mean(groups[t,arm,str(s)]) for s in steps],label=arm,color=colors[arm])
        ax[i].set(title=t,xlabel='Optimizer update',ylabel='Mean effective d across groups')
        ax[i].legend(fontsize='x-small')
    save(fig,'training_feedback')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    render(a.bundle,a.out)
