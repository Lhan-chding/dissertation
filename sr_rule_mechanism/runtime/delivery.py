"""Build the offline scientific record after all registered GPU jobs finish."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from . import analysis
from .evaluation import _atomic_json, read_rows
from .evaluation_panels import encode, sha


def training_tables(run,matrix,out):
    paths=[]
    series=[]
    states=[]
    for entry in matrix:
        prefix=run/'paths'/entry['task']/entry['parent']/f"r{entry['replicate']}"/entry['arm']
        before=None
        for step in range(25):
            folder=prefix/f'step-{step:03d}'
            p=folder/'COMMIT.json'
            commit=json.loads(p.read_text())
            if commit['previous_commit_sha256']!=before or commit['step']!=step:
                raise ValueError('Discontinuous training path '+str(p))
            before=sha(p)
            statefile=folder/'state.pt'
            if statefile.exists():
                retention='FULL_RESUME'
                if statefile.stat().st_size==0:
                    raise ValueError('Empty checkpoint: '+str(statefile))
            else:
                retention=json.loads((folder/'RETENTION.json').read_text())['retention']
                if retention!='REPLAY_ONLY' or step in (0,2,8,16,24):
                    raise ValueError('Missing retained state: '+str(statefile))
            states.append(dict(run_id=entry['run_id'],step=step,retention=retention,
                               full_state_path=str(statefile) if statefile.exists() else '',
                               state_sha256=commit['state_sha256'],policy_sha256=commit['policy_sha256'],
                               commit_path=str(p),commit_sha256=before))
            if step:
                gs=list(read_rows(folder/'GROUPS.jsonl'))
                if len(gs)!=16 or sum(len(g['request_ids']) for g in gs)!=128:
                    raise ValueError('Missing training group observations')
                series.append(dict(run_id=entry['run_id'],task=entry['task'],arm=entry['arm'],
                              parent=entry['parent'],train_seed=entry['train_seed'],step=step,
                              d_nominal=analysis.mean(g['d_nominal'] for g in gs),
                              d_effective=analysis.mean(g['d_effective'] for g in gs),
                              strict_success=sum(g['strict_success_count'] for g in gs)/128,
                              unknown=sum(g['unknown_count'] for g in gs)/128,
                              group_states=encode(Counter(g['semantic_group_state'] for g in gs))))
        paths.append(dict(entry,status='COMPLETE',committed_steps=24,training_responses=3072,
                          final_policy_sha256=commit['policy_sha256'],commit_sha256=before))
    analysis.write_csv(out/'formal_paths.csv',paths)
    analysis.write_csv(out/'training_dynamics.csv',series)
    analysis.write_csv(out/'checkpoint_inventory.csv',states)


def claims(contrasts,out):
    report=['# 规则覆盖实验结果','',
            '固定两个父谱系，每个谱系三个独立训练种子。下表按谱系等权，区间同时重采样谱系内训练种子和结构内测试题。','',
            '| 任务 | 读数 | 比较 | 差值（百分点） | 95% 区间（百分点） |','|---|---|---|---:|---:|']
    rows=[]
    for row in contrasts:
        lo,hi=row['CI95_seed_low'],row['CI95_seed_high']
        status='正向' if lo>0 else ('反向' if hi<0 else '方向不确定')
        left,right=row['left'],row['right']
        effect=row['difference']
        rows.append(dict(comparison=row['contrast_id'],task=row['task'],panel=row['panel'],metric=row['metric'],
                         contrast=f'{left} minus {right}',status=status,difference=effect,CI95_low=lo,CI95_high=hi,
                         scope='两个固定父谱系、各三个继续训练种子、已冻结的图表任务',
                         evidence='analysis/contrasts.csv; analysis/root_metrics.csv; analysis/paired_bootstrap.json'))
        if row['contrast_id']<=5:
            report.append(f"| {row['task']} | {row['metric']} | {left} − {right} | {100*effect:+.2f} | [{100*lo:+.2f}, {100*hi:+.2f}] |")
    report.extend(['','独立生成时同题两授权同时成功的主指标为 Q_ind。任务 A 按选集正确计，任务 B 按授权绑定正确计。逐次配对的 Q_pair、S/B/A 联合、两侧得分和未知分母见 root_metrics.csv 与 endpoint_panels.csv。','',
                   '每个比较的六个配对差值、各谱系均值与标准差、固定路径区间及 99% 敏感性区间见 paired_bootstrap.json。'])
    report.extend(['','## 单步奖励干预','','在同一起点和同一批回答上，先算真实优势减去零优势对照的来源偏好变化，再比较 75% 与 0% 冲突。下表按固定锚点计算，单位为自然对数。','',
                   '| 锚点 | 交互效应 | 95% 固定锚点区间 |','|---|---:|---:|'])
    with (out/'e1_effects.csv').open() as stream:
        for r in csv.DictReader(stream):
            if (r['structure'],r['authority'],r['metric'],r['contrast'],r['pooled'])!=(
                    'ALL','chart','source_M','exposure_interaction_true_minus_zero','False'):
                continue
            lo,hi,effect=map(float,(r['ci95_low'],r['ci95_high'],r['estimate']))
            status='正向' if lo>0 else ('反向' if hi<0 else '方向不确定')
            rows.append(dict(comparison='E1/'+r['anchor_id'],task='A_TIES',panel='PROBE_CONFIRM',
                             metric='chart source margin',contrast=r['contrast'],status=status,difference=effect,
                             CI95_low=lo,CI95_high=hi,scope=r['anchor_mode']+' / '+r['anchor_id'],
                             evidence='analysis/e1_effects.csv; analysis/e1_branch_manifest.jsonl'))
            report.append(f"| {r['anchor_id']} | {effect:+.3f} | [{lo:+.3f}, {hi:+.3f}] |")
    for c in contrasts[:5]:
        meaning='区间覆盖零' if c['CI95_seed_low']<=0<=c['CI95_seed_high'] else (
                '区间位于零以上' if c['CI95_seed_low']>0 else '区间位于零以下')
        report.append(f"\n{c['task']} 的 {c['left']} 相对 {c['right']}，在 {c['metric']} 上{meaning}。")
    report.extend(['','## 可追溯记录','',
                   '48 条训练路径及末步策略哈希见 formal_paths.csv。四状态获得与丢失按同题同 draw 记录于 joint_transitions.csv。反事实相关响应与无关不变性保留所有分配边，见 root_metrics.csv 的 SWAPS 行。OOD、无平局保持与双向迁移逐题结果保留各自面板标识。',
                   '', '候选分数估计给定序列化下有限候选之间的相对偏好。E1 区间描述对应锚点的题目抽样不确定性。图表保持面板只覆盖原图表计算任务。'])
    analysis.write_csv(out/'CLAIM_EVIDENCE_MATRIX.csv',rows)
    (out/'RESULTS_REPORT_zh.md').write_text('\n'.join(report)+'\n')


class CompactArchive:
    """Index every selected scientific asset with a recoverable content identity."""
    def __init__(self,z):
        self.z=z
        self.records=[]
        self.members=set()

    def add(self,p,name):
        p=Path(p)
        if name in self.members:
            return
        self.members.add(name)
        h=hashlib.sha256()
        with p.open('rb') as src,self.z.open(name,'w',force_zip64=True) as dest:
            while chunk:=src.read(1<<20):
                h.update(chunk)
                dest.write(chunk)
        self.records.append(dict(member=name,sha256=h.hexdigest(),bytes=p.stat().st_size,included=True))

    def external(self,p,expected_sha=None,retention=None):
        self.records.append(dict(path=str(p),sha256=expected_sha or sha(p),bytes=Path(p).stat().st_size,
                                 included=False,retention=retention))

    def texts(self,raw_path,name,nested):
        """Save the exact completion used to rescore; token traces stay in the external inventory."""
        h=hashlib.sha256()
        raw_sha=hashlib.sha256()
        size=0
        with raw_path.open('rb') as src,self.z.open(name,'w',force_zip64=True) as dest:
            for line in src:
                raw_sha.update(line)
                if not line.endswith(b'\n'):
                    continue
                row=json.loads(line)
                raw=row['raw'] if nested else row
                kept={k:raw[k] for k in ('request_id','finish_reason','full_text','completion_token_count',
                                          'policy_sha256','reference_sha256')}
                if nested:
                    kept.update(request=row['request'],endpoint=row['endpoint'],score=row['score'])
                data=(encode(kept)+'\n').encode()
                dest.write(data);h.update(data);size+=len(data)
        self.records.append(dict(member=name,sha256=h.hexdigest(),bytes=size,included=True))
        self.external(raw_path,raw_sha.hexdigest(),'FULL_TRAJECTORY')


def package(bundle,run,out):
    dst=out/'SR_RULE_COMPACT.zip'
    tmp=dst.with_suffix('.building')
    code=Path(__file__).resolve().parents[1]
    with zipfile.ZipFile(tmp,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3,allowZip64=True) as z:
        a=CompactArchive(z)
        for p in code.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix in ('.py','.sh','.json','.md'):
                a.add(p,'code/sr_rule_mechanism/'+p.relative_to(code).as_posix())
        for p in bundle.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc':
                a.add(p,'bundle/'+p.relative_to(bundle).as_posix())
        for folder in ('analysis','evaluation/freeze','training_design','probe_inputs','probe_cache','mechanism','queue/specs','queue/done'):
            base=run/folder
            for p in base.rglob('*'):
                if not p.is_file() or p in (tmp,dst) or p.name.endswith('.zip.sha256') or p.name.endswith('.lock'):
                    continue
                if p.suffix=='.pt':
                    a.external(p,retention='POLICY_ONLY' if p.name=='policy.pt' else 'UPDATE_VECTOR')
                else:
                    a.add(p,'run/'+p.relative_to(run).as_posix())
        for p in run.glob('*.json*'):
            if p.is_file():
                a.add(p,'run/'+p.name)
        for p in run.glob('evaluation/*/*/*/*/*/RECEIPT.json'):
            a.add(p,'run/'+p.relative_to(run).as_posix())
            for raw in sorted(p.parent.glob('attempt-*.jsonl')):
                a.texts(raw,'text/'+raw.relative_to(run).as_posix(),nested=True)
        for p in run.glob('paths/*/*/*/*/step-*/COMMIT.json'):
            base=p.parent
            a.add(p,'run/'+p.relative_to(run).as_posix())
            info=json.loads(p.read_text())
            for f in base.iterdir():
                name='run/'+f.relative_to(run).as_posix()
                if f.name=='RAW.jsonl':
                    a.texts(f,'text/'+f.relative_to(run).as_posix(),nested=False)
                elif f.name=='state.pt':
                    a.external(f,info['state_sha256'],'FULL_RESUME')
                elif f.name in ('TRACES.jsonl','RNG.pt'):
                    a.external(f,info['artifact_sha256'][f.name])
                elif f.is_file():
                    a.add(f,name)
        for p in (run/'images').rglob('*.png'):
            a.add(p,'run/'+p.relative_to(run).as_posix())
        z.writestr('ARTIFACT_MANIFEST.json',encode(dict(files=a.records,
                   offline_rescore='python -m sr_rule_mechanism.runtime.delivery --rescore EXTRACTED_DIRECTORY (PYTHONPATH=code)')))
    os.replace(tmp,dst)
    digest=sha(dst)
    dst.with_suffix('.zip.sha256').write_text(f'{digest}  {dst.name}\n')
    return dst


def rescore(extracted):
    from .scorer import score_response
    bundle=extracted/'bundle'
    design=extracted/'run/evaluation/freeze'
    cases={(row['root_id'],row['view']):row['materialized']['private_case'] for row in read_rows(design/'cases.jsonl')}
    checked=0
    for path in (extracted/'text/evaluation').rglob('attempt-*.jsonl'):
        for row in read_rows(path):
            req=row['request']
            actual=score_response(row['full_text'],cases[req['root_id'],req['view']],row['finish_reason'],bundle=bundle)
            if encode(actual)!=encode(row['score']):
                raise ValueError('Offline score differs: '+row['request_id'])
            checked+=1
    for path in (extracted/'text/paths').rglob('RAW.jsonl'):
        local=(extracted/'run'/path.relative_to(extracted/'text')).parent
        groups=list(read_rows(local/'CASES.jsonl'))
        index={rid:g['private_case'] for g in groups for rid in g['request_ids']}
        scores={r['request_id']:r for r in read_rows(local/'SCORES.jsonl')}
        for r in read_rows(path):
            rid=r['request_id']
            actual=dict(score_response(r['full_text'],index[rid],r['finish_reason'],bundle=bundle),request_id=rid)
            if encode(actual)!=encode(scores[rid]):
                raise ValueError('Offline training score differs: '+rid)
            checked+=1
    if checked!=147456+221184+9216+9216+128:
        raise ValueError('Missing offline raw responses')
    root_file=extracted/'run/analysis/root_metrics.csv'
    with root_file.open() as stream:
        roots=[]
        for row in csv.DictReader(stream):
            if row['panel'] not in ('AUTH_MAIN','RETENTION') or row['step'] not in ('0','24'):
                continue
            row['step'],row['replicate']=int(row['step']),int(row['replicate'])
            for key in ('chart','Q_ind','retention_SBA'):
                if row.get(key):
                    row[key]=float(row[key])
            roots.append(row)
    matrix=json.loads((bundle/'config/run_matrix.json').read_text())
    repeats=[dict(label,**result) for label,result in analysis.paired_contrasts(bundle,matrix,roots)]
    expected=json.loads((extracted/'run/analysis/paired_bootstrap.json').read_text())
    if encode(repeats)!=encode(expected):
        raise ValueError('Offline paired bootstrap differs from delivery')
    return dict(verified_scores=checked,verified_contrasts=len(repeats))


def finish(bundle,run):
    queue=json.loads((run/'queue/plan.json').read_text())
    for entry in queue:
        receipt=Path(entry['receipt'])
        if not receipt.is_file() and entry['id']!='delivery':
            raise ValueError('Campaign item is pending: '+entry['id'])
    contrasts=analysis.analyze(bundle,run)
    from .probe_analysis import analyze as mechanism
    out=run/'analysis'
    mechanism(run,out)
    training_tables(run,analysis.seal(bundle,run),out)
    from .analysis_figures import render
    render(bundle,out)
    claims(contrasts,out)
    shutil.copyfile(bundle/'reference/history_full_review_20261207.md',out/'HISTORICAL_REVIEW.md')
    return package(bundle,run,out)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle',type=Path)
    p.add_argument('--run',type=Path)
    p.add_argument('--rescore',type=Path)
    a=p.parse_args()
    if a.rescore:
        print(encode(rescore(a.rescore)))
    elif a.bundle and a.run:
        print(finish(a.bundle,a.run))
    else:
        p.error('Provide --bundle and --run, or --rescore')


if __name__=='__main__':
    main()
