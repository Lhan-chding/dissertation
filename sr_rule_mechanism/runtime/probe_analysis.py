"""Offline E0 table joins and E1 paired, stratified fixed-anchor inference."""
from __future__ import annotations

import csv
import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

from .e1 import BRANCHES
from .probe_cases import STRUCTURES, compact, file_sha, save_json


def interval_weights(strata):
    """The same bootstrap roots travel together across arms, exposures and checkpoints."""
    rng = np.random.default_rng(2026120791)
    draws = np.zeros((10000,len(strata)),dtype=np.float64)
    for stratum in sorted(set(strata)):
        indices = np.flatnonzero(np.array(strata)==stratum)
        n = len(indices)
        counts = rng.multinomial(n,np.repeat(1/n,n),size=len(draws))
        draws[:,indices] = counts / len(strata)
    return draws


def _summarize(vectors, strata, label):
    if not vectors:
        return []
    names = list(vectors)
    values = np.column_stack([vectors[k] for k in names])
    results = []
    for structure in ("ALL",*STRUCTURES):
        idx = np.arange(len(strata)) if structure=="ALL" else np.flatnonzero(np.asarray(strata)==structure)
        v = values[idx,:]
        if len(v) != (128 if structure=="ALL" else 32) or not np.isfinite(v).all():
            raise ValueError("Incomplete E1 root-level contrast")
        boot = interval_weights([strata[i] for i in idx]) @ v
        intervals = np.quantile(boot,[.025,.975,.005,.995],axis=0)
        for j,(authority,metric,contrast) in enumerate(names):
            lo,hi,lo99,hi99 = intervals[:,j]
            results.append(dict(label,structure=structure,authority=authority,metric=metric,contrast=contrast,
                                roots=len(idx),estimate=float(v[:,j].mean()),ci95_low=lo,ci95_high=hi,
                                ci99_low=lo99,ci99_high=hi99))
    return results


def e1_contrasts(post, pre, anchor_records):
    """Inputs key scientific roots before differencing. Shuffle is a finite local control."""
    rows, trajectory = [], []
    pooled = defaultdict(list)
    root_order = None
    for anchor_id, anchor in anchor_records.items():
        states = post[anchor_id]
        if set(states)!={(e,b) for e in (0,75) for b in BRANCHES}:
            raise ValueError("Incomplete E1 state branch family " + anchor_id)
        target = set(pre[anchor_id])
        if len(target)!=256 or any(set(panel)!=target for panel in states.values()):
            raise ValueError("E1 states do not contain the same 128 roots and both authorities")
        roots = sorted({(structure,root) for structure,root,_ in target})
        if root_order is not None and roots != root_order:
            raise ValueError("E1 anchor roots differ")
        root_order = roots
        vectors = {}
        for authority in ("chart","list"):
            keys = [(s,r,authority) for s,r in roots]
            for metric in ("source_M","exec_M"):
                before = np.array([pre[anchor_id][k][metric] for k in keys])
                get = lambda e,b: np.array([states[e,b][k][metric] for k in keys])
                for e in (0,75):
                    true, zero = get(e,"TRUE"),get(e,"ZERO")
                    shuffled = np.stack([get(e,b) for b in BRANCHES[2:]])
                    vectors[authority,metric,f"true_minus_zero_{e}"] = true-zero
                    vectors[authority,metric,f"true_minus_shuffle_mean_{e}"] = true-shuffled.mean(axis=0)
                    for b in BRANCHES:
                        diff = get(e,b)-before
                        vectors[authority,metric,f"{b.lower()}_minus_pre_{e}"] = diff
                    for i in range(4):
                        vectors[authority,metric,f"true_minus_shuffle_{i}_{e}"] = true-shuffled[i]
                for control in ("zero","shuffle_mean"):
                    v = vectors[authority,metric,f"true_minus_{control}_75"]-vectors[authority,metric,f"true_minus_{control}_0"]
                    vectors[authority,metric,f"exposure_interaction_true_minus_{control}"] = v
                for i,(structure,root) in enumerate(roots):
                    trajectory.append(dict(anchor_id=anchor_id,structure=structure,root_id=root,
                                           authority=authority,metric=metric,before=before[i],
                                           true_minus_zero_0=vectors[authority,metric,"true_minus_zero_0"][i],
                                           true_minus_zero_75=vectors[authority,metric,"true_minus_zero_75"][i]))
        label=dict(anchor_id=anchor_id,anchor_mode=anchor["mode"],state_arm=anchor["arm"],
                   step=anchor["step"],pooled=False)
        strata=[s for s,_ in roots]
        rows.extend(_summarize(vectors,strata,label))
        pooled[anchor["mode"],anchor["arm"],anchor["step"]].append(vectors)
    for (mode,arm,step), pair in pooled.items():
        if len(pair)!=2:
            raise ValueError("E1 pooling requires two complete anchor lineages/seeds")
        vectors = {k:(pair[0][k]+pair[1][k])/2 for k in pair[0]}
        rows.extend(_summarize(vectors,[s for s,_ in root_order],
                               dict(anchor_id="EQUAL_WEIGHT",anchor_mode=mode,state_arm=arm,step=step,pooled=True)))
    return rows,trajectory


def _csv(path, rows):
    with Path(path).open("w",newline="") as stream:
        writer = csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _flatten(row, endpoint):
    result = row["metrics"]
    source = result.get("source",{})
    return dict(checkpoint=endpoint,split=row["split"],root_id=row["root_id"],structure=row["structure"],
                authority=row["authority"],source_M=source.get("margin"),source_qC=source.get("q_chart"),
                source_qL=source.get("q_list"),source_logmass=source.get("logmass"),
                source_other_mass=(sum(c["q"] for c in source["classes"])-source["q_chart"]-source["q_list"]
                                   if source else None),
                exec_M=result["exec_M"],placebo_M=result["placebo_M"],
                exec_ell_C=result["chart"]["margin"],exec_ell_L=result["list"]["margin"],
                exec_ell_P=result["placebo"]["margin"],
                candidate_total_logmass_C=result["chart"]["logmass"],
                candidate_total_logmass_L=result["list"]["logmass"],
                candidate_total_logmass_P=result["placebo"]["logmass"],
                sensitivity_two_orders_exec_M=(row.get("metrics_two_orders") or {}).get("exec_M"),
                candidate_artifact=row["candidate_path"])


class _Parquet:
    def __init__(self,path,schema):
        import pyarrow.parquet as pq
        self.schema = schema
        self.writer = pq.ParquetWriter(path,schema,compression="zstd")
        self.rows = []

    def add(self,row):
        self.rows.append(row)
        if len(self.rows)>=8192:
            self.flush()

    def flush(self):
        import pyarrow as pa
        if self.rows:
            self.writer.write_table(pa.Table.from_pylist(self.rows,self.schema))
            self.rows.clear()

    def close(self):
        self.flush()
        self.writer.close()


def _tables(run, out, receipts):
    import pyarrow as pa

    panels = json.loads((run/"DESIGN_FREEZE.json").read_text())["probe_manifest"]
    manifest = { (r["split"],r["root_id"],r["authority"]):r
                 for r in map(json.loads,(run/panels["path"]).read_text().splitlines())}
    scores = _Parquet(out/"probe_scores.parquet",pa.schema([
        ("checkpoint",pa.string()),("policy_sha256",pa.string()),("split",pa.string()),("root",pa.string()),
        ("structure",pa.string()),("authority",pa.string()),("prefix",pa.string()),("candidate_index",pa.int32()),
        ("induced_selected",pa.list_(pa.string())),("token_count",pa.int32()),
        ("candidate_logprob_sum",pa.float64()),("candidate_logprob_per_token_min",pa.float64()),
        ("logmass_class",pa.float64()),("logmass_total",pa.float64()),("q_class",pa.float64())]))
    free = _Parquet(out/"probe_free.parquet",pa.schema([
        ("checkpoint",pa.string()),("policy_sha256",pa.string()),("split",pa.string()),("root",pa.string()),
        ("authority",pa.string()),("mode",pa.string()),("seed",pa.int64()),("raw_path",pa.string()),
        ("sha256",pa.string()),("finish_reason",pa.string()),("S",pa.int8()),("B",pa.int8()),
        ("A",pa.int8()),("J",pa.int8()),("J_eval",pa.int8()),("c_known",pa.bool_()),
        ("behavior_class",pa.string())]))
    all_metrics, endpoints = [],{}
    try:
        for receipt in receipts:
            endpoint = receipt["job"]
            evidence = Path(receipt["metrics_path"])
            if file_sha(evidence) != receipt["metrics_sha256"]:
                raise ValueError("Mechanism index changed")
            policy = receipt["endpoint"]["policy"]
            by_root = {}
            for row in json.loads(evidence.read_text()):
                split,root,authority = (row[k] for k in ("split","root_id","authority"))
                values = _flatten(row,endpoint)
                all_metrics.append(values)
                if split=="PROBE_CONFIRM":
                    by_root[row["structure"],root,authority] = values
                candidate_file = Path(row["candidate_path"])
                if file_sha(candidate_file)!=row["candidate_sha256"]:
                    raise ValueError("Candidate scores changed")
                capture = json.loads(candidate_file.read_text())["result"]["scores"]
                families = manifest[split,root,authority]["plan"]["families"]
                base = dict(checkpoint=endpoint,policy_sha256=policy,split=split,root=root,authority=authority)
                for view,family in families.items():
                    masses = row["metrics"][view]
                    classes = {tuple(c["selected"]):c for c in masses["classes"]}
                    for i,(c,s) in enumerate(zip(family["candidates"],capture[view]["candidates"],strict=True)):
                        group = classes[tuple(c["induced"])]
                        scores.add(dict(base,structure=row["structure"],prefix=view,candidate_index=i,
                                        induced_selected=c["induced"],token_count=s["token_count"],
                                        candidate_logprob_sum=s["logprob"],candidate_logprob_per_token_min=min(s["token_logprobs"]),
                                        logmass_class=group["logmass"],logmass_total=masses["logmass"],q_class=group["q"]))
                for item in row["behavior"]:
                    path = Path(item["path"])
                    if file_sha(path) != item["sha256"]:
                        raise ValueError("Free behavior file changed")
                    record = json.loads(path.read_text())
                    raw, score = record["result"]["raw"], record["result"]["score"]
                    free.add(dict(base,mode=item["mode"],raw_path=str(path),sha256=item["sha256"],
                                  seed=record["identity"]["seed"],finish_reason=raw["finish_reason"],
                                  **{k:score.get(k) for k in ("S","B","A","J","J_eval","c_known","behavior_class")}))
            endpoints[endpoint] = by_root
    finally:
        scores.close()
        free.close()
    _csv(out/"probe_metrics.csv",all_metrics)
    return endpoints


def analyze(run, output):
    run, out = Path(run),Path(output)
    out.mkdir(exist_ok=True,parents=True)
    queue = json.loads((run/"queue/plan.json").read_text())
    receipts = [json.loads(Path(job["receipt"]).read_text()) for job in queue if job["id"].startswith("probe/")]
    updates = [json.loads(Path(job["receipt"]).read_text()) for job in queue if job["id"].startswith("e1/update/")]
    if len(updates)!=72:
        raise ValueError("All 72 primary gradient interventions are required")
    metrics = _tables(run,out,receipts)
    anchors, pre, post = {},{},defaultdict(dict)
    with (out/"e1_branch_manifest.jsonl").open("w") as stream:
        for row in updates:
            anchor,branch = row["anchor"], row["intervention"]["branch"]
            tag,exposure = anchor["id"],row["exposure"]
            anchors[tag]=anchor
            post[tag][exposure,branch] = metrics[f"probe/post/{tag}/{exposure}/{branch}"]
            if anchor["mode"]=="HISTORICAL_SATDOSE":
                before = "probe/legacy/"+tag
            elif not anchor["step"]:
                before = "probe/new/"+anchor["parent"]+"/START"
            else:
                before = f"probe/new/A_TIES/{anchor['parent']}/r1/{anchor['arm']}/08"
            pre[tag] = metrics[before]
            stream.write(compact(row)+"\n")
    effects,root_effects = e1_contrasts(post,pre,anchors)
    _csv(out/"e1_effects.csv",effects)
    _csv(out/"e1_paired_roots.csv",root_effects)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(7,3.5),layout="constrained")
    main=[r for r in effects if r["structure"]=="ALL" and not r["pooled"] and r["authority"]=="chart"
          and r["metric"]=="source_M" and r["contrast"]=="exposure_interaction_true_minus_zero"]
    for i,r in enumerate(main):
        ax.plot([r["ci95_low"],r["ci95_high"]],[i,i],color="#315778")
        ax.scatter(r["estimate"],i,color="#154469")
    ax.set_yticks(range(len(main)),[r["anchor_id"] for r in main])
    ax.set_xlabel("Chart-authorized source interaction (nats), conditional 95% interval")
    ax.axvline(0,color="#999999",linewidth=.75)
    for ext in ("png","pdf"):
        fig.savefig(out/("e1_source_interaction."+ext),dpi=200)
    plt.close(fig)
    result = dict(checkpoints=len(receipts),e1_updates=len(updates),e1_effects=len(effects))
    save_json(out/"MECHANISM_ANALYSIS.json",result)
    return result
