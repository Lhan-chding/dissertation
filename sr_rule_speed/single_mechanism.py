"""CPU-only E0 trajectories and E1 local update analysis for the frozen r1 campaign."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from sr_rule_mechanism.runtime.analysis import write_csv
from sr_rule_mechanism.runtime.e1 import BRANCHES
from sr_rule_mechanism.runtime.probe_analysis import _tables, e1_contrasts, interval_weights
from sr_rule_mechanism.runtime.probe_cases import STRUCTURES, compact, file_sha, save_json

ARMS = ("ALIGN", "PLACEBO", "C100", "M50", "MZERO_L")
METRICS = ("source_M", "exec_M", "placebo_M")
CLASSES = ("correct_induced_and_follow", "correct_induced_but_deviates",
           "wrong_induced_and_follow", "wrong_induced_but_correct_selection", "other_or_unknown")
PRIMARY = (("source_M", "exposure_interaction_true_minus_zero"), ("exec_M", "true_minus_zero_0"))


def trajectories():
    states = {}
    for cohort, starts, arms, steps in (
            ("new", ("b0", "b1"), ARMS, (2, 8, 16, 24)),
            ("legacy", ("11031", "11032"), ("T0", "T1"), (8, 16, 24))):
        for parent in starts:
            start = f"probe/new/{parent}/START" if cohort == "new" else f"probe/legacy/{parent}/START/00"
            states[start] = cohort, parent, "START", 0, start
            for arm in arms:
                for step in steps:
                    prefix = f"new/A_TIES/{parent}/r1" if cohort == "new" else f"legacy/{parent}"
                    states[f"probe/{prefix}/{arm}/{step:02d}"] = cohort, parent, arm, step, start
    return states


def read_receipts(run, states):
    plan = json.loads((run / "queue/plan.json").read_bytes())
    probes, updates = {}, {}
    for item in plan:
        job = item["id"]
        if job not in states and not job.startswith(("probe/post/", "e1/update/")):
            continue
        receipt = json.loads((run / item["receipt"]).read_bytes())
        if receipt.get("job") != job or receipt.get("status") != "COMPLETE":
            raise ValueError(f"Missing or mismatched receipt for {job}")
        group = probes if job.startswith("probe/") else updates
        if job in group:
            raise ValueError(f"Duplicate plan entry for {job}")
        group[job] = receipt
    post_ids = {job.replace("e1/update/", "probe/post/", 1) for job in updates}
    if len(updates) != 72 or set(probes) != set(states) | post_ids:
        raise ValueError("Incomplete r1, historical or E1 mechanism matrix")
    panel = json.loads((run / "DESIGN_FREEZE.json").read_bytes())["probe_manifest"]
    if file_sha(run / panel["path"]) != panel["sha256"] or any(
            r["endpoint"]["panel_sha"] != panel["sha256"] for r in probes.values()):
        raise ValueError("Mechanism probes differ from the frozen panel")
    return probes, updates


def e0_rows(states, panels):
    keys = sorted(panels[next(iter(states))])
    strata = [s for s, _, a in keys if a == "chart"]
    if Counter(strata) != {s: 32 for s in STRUCTURES}:
        raise ValueError("Incomplete E0 confirm root strata")
    roots = [(s, r) for s, r, a in keys if a == "chart"]
    expected = {(s, r, a) for s, r in roots for a in ("chart", "list")}
    weights = interval_weights(strata)
    if any(set(panel) != expected for panel in panels.values()):
        raise ValueError("Unmatched mechanism roots or authority views")
    rows = []
    for job, (cohort, parent, arm, step, start) in states.items():
        for auth in ("chart", "list"):
            index = [(s, r, auth) for s, r in roots]
            current, initial = (np.asarray([[panels[tag][k][m] for m in METRICS] for k in index])
                                for tag in (job, start))
            if not np.isfinite(current).all():
                raise ValueError(f"Nonfinite E0 readout at {job}")
            delta = current - initial
            ci = np.quantile(weights @ delta, [.025, .975], axis=0)
            for structure in ("ALL", *STRUCTURES):
                mask = np.ones(len(roots), dtype=bool) if structure == "ALL" else np.array(strata) == structure
                for col, metric in enumerate(METRICS):
                    rows.append(dict(checkpoint=job, cohort=cohort, parent=parent, arm=arm, step=step,
                                     authority=auth, structure=structure, metric=metric, n=int(sum(mask)),
                                     estimate=float(current[mask, col].mean()), delta_start=float(delta[mask, col].mean()),
                                     ci95_low=ci[0, col] if structure == "ALL" else None,
                                     ci95_high=ci[1, col] if structure == "ALL" else None))
    return rows


def serialization(out, expected_jobs):
    by_state = defaultdict(list)
    with (out / "probe_metrics.csv").open() as stream:
        for row in csv.DictReader(stream):
            if row["split"] == "PROBE_SERIALIZATION":
                by_state[row["checkpoint"], row["authority"]].append(
                    [float(row["sensitivity_two_orders_exec_M"]), float(row["exec_M"])])
    if set(by_state) != {(job, auth) for job in expected_jobs for auth in ("chart", "list")}:
        raise ValueError("Missing or unexpected checkpoint on serialization panel")
    rows = []
    for (job, auth), records in sorted(by_state.items()):
        if len(records) != 32:
            raise ValueError(f"Incomplete serialization panel at {job}")
        two, full = np.asarray(records).T
        diff = full - two
        rows.append(dict(checkpoint=job, authority=auth, roots=len(two), mean_two_orders=two.mean(),
                         mean_all_orders=full.mean(), sign_agreement=float(np.mean(np.sign(two) == np.sign(full))),
                         paired_correlation=(np.corrcoef(two, full)[0, 1] if two.std() and full.std() else None),
                         mean_difference=diff.mean(), difference_min=diff.min(), difference_max=diff.max(),
                         difference_q05=np.quantile(diff, .05), difference_median=np.median(diff),
                         difference_q95=np.quantile(diff, .95)))
    write_csv(out / "probe_serialization.csv", rows)


def behavior(out, panels):
    import pyarrow.parquet as pq

    groups = defaultdict(dict)
    for row in pq.read_table(out / "probe_free.parquet").to_pylist():
        if row["split"] != "PROBE_CONFIRM":
            continue
        group = groups[row["checkpoint"], row["authority"], row["mode"]]
        if row["root"] in group:
            raise ValueError("Duplicate assigned PROBE_FREE root")
        group[row["root"]] = row
    results = []
    for job, panel in panels.items():
        post = job.startswith("probe/post/")
        for auth in ("chart", "list"):
            natural = groups[job, auth, "natural"]
            for mode in (("natural",) if post else ("natural", "forced_chart", "forced_list")):
                sample = groups[job, auth, mode]
                if len(sample) != (16 if post else 32) or set(sample) != set(natural):
                    raise ValueError(f"Incomplete paired free-behavior panel at {job}/{auth}/{mode}")
                counts = Counter(r["behavior_class"] for r in sample.values())
                if set(counts) - set(CLASSES):
                    raise ValueError("Unknown five-state code")
                keys = [k for k in panel if k[2] == auth and k[1] in sample]
                rows = list(sample.values())
                result = dict(checkpoint=job, authority=auth, mode=mode, roots=len(rows))
                result.update({f"correct_{k}": sum(r[k] == 1 for r in rows) for k in ("S", "B", "A", "J_eval")})
                result.update(known=sum(r["c_known"] is True for r in rows),
                              unknown=sum(r["c_known"] is not True for r in rows),
                              completed=sum(r["finish_reason"] in ("balanced", "eos") for r in rows),
                              gained_S=sum(r["S"] == 1 and natural[r["root"]]["S"] != 1 for r in rows),
                              lost_S=sum(r["S"] != 1 and natural[r["root"]]["S"] == 1 for r in rows),
                              paired_source_M=np.mean([panel[k]["source_M"] for k in keys]),
                              paired_exec_M=np.mean([panel[k]["exec_M"] for k in keys]))
                result.update({k: counts[k] for k in CLASSES})
                results.append(result)
    write_csv(out / "probe_free_behavior.csv", results)
    return groups


def interventions(out, updates, probes, panels, free):
    anchors, pre, post = {}, {}, defaultdict(dict)
    batches, branch_rows = {}, []
    with (out / "e1_branch_manifest.jsonl").open("w") as stream:
        for job, row in sorted(updates.items()):
            anchor, branch, exposure = row["anchor"], row["intervention"]["branch"], row["exposure"]
            tag = anchor["id"]
            if job != f"e1/update/{tag}/{exposure}/{branch}":
                raise ValueError(f"E1 update identity mismatch at {job}")
            post_job = f"probe/post/{tag}/{exposure}/{branch}"
            if anchor["mode"] == "HISTORICAL_SATDOSE":
                before = "probe/legacy/" + tag
            elif anchor["step"]:
                before = f"probe/new/A_TIES/{anchor['parent']}/r1/{anchor['arm']}/08"
            else:
                before = f"probe/new/{anchor['parent']}/START"
            if (row["pre_state"]["policy_sha256"] != probes[before]["endpoint"]["policy"]
                    or row["policy_sha256"] != probes[post_job]["endpoint"]["policy"]):
                raise ValueError(f"E1 probe policy mismatch at {job}")
            identity = (row["raw_sha256"], row["raw_tokens_sha256"], row["sampler_logprobs_sha256"],
                        row["rollout_source"], row["pre_state"])
            if batches.setdefault((tag, exposure), identity) != identity or anchors.setdefault(tag, anchor) != anchor:
                raise ValueError(f"E1 branches do not share the registered batch and anchor at {job}")
            pre[tag], post[tag][exposure, branch] = panels[before], panels[post_job]
            stream.write(compact(row) + "\n")
            for auth in ("chart", "list"):
                after_free, before_free = (free[j, auth, "natural"] for j in (post_job, before))
                if any(root not in before_free or r["seed"] != before_free[root]["seed"]
                       for root, r in after_free.items()):
                    raise ValueError("E1 natural generations have unmatched pre/post root or view seed")
                branch_rows.append(dict(anchor_id=tag, exposure=exposure, branch=branch, authority=auth,
                    delta_l2_norm=row["delta_l2_norm"], changed_rows=row["intervention"]["changed_rows"],
                    rollout_source=row["rollout_source"], replay_status=(row.get("historical_comparison") or {}).get("status"),
                    n=len(after_free), natural_S_pre=sum(before_free[r]["S"] == 1 for r in after_free),
                    natural_S_post=sum(r["S"] == 1 for r in after_free.values())))
    effects, paired = e1_contrasts(post, pre, anchors)
    write_csv(out / "e1_branch_behavior.csv", branch_rows)
    write_csv(out / "e1_effects.csv", effects)
    write_csv(out / "e1_paired_roots.csv", paired)
    return effects, branch_rows


def plots(out, e0, effects, branch_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, basename):
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{basename}.{ext}", dpi=160)
        plt.close(fig)

    all_roots = {(r["cohort"], r["authority"], r["parent"], r["arm"], r["step"], r["metric"]): r["estimate"]
                 for r in e0 if r["structure"] == "ALL"}
    for cohort, parents, arms, steps in (("new", ("b0", "b1"), ARMS, (2, 8, 16, 24)),
                                         ("legacy", ("11031", "11032"), ("T0", "T1"), (8, 16, 24))):
        fig, axes = plt.subplots(2, 3, figsize=(12, 6), layout="constrained")
        for i, auth in enumerate(("chart", "list")):
            for j, metric in enumerate(METRICS):
                ax = axes[i, j]
                for color, arm in enumerate(arms):
                    for k, parent in enumerate(parents):
                        base = all_roots[cohort, auth, parent, "START", 0, metric]
                        later = [all_roots[cohort, auth, parent, arm, s, metric] for s in steps]
                        ax.plot((0, *steps), (base, *later), ("o-", "x--")[k], color=f"C{color}",
                                markersize=3, linewidth=1, label=f"{arm} {parent}")
                ax.set(xlabel="Update", ylabel="Mean log odds (nats)", title=f"{auth} / {metric}")
        axes[0, -1].legend(fontsize=6, ncol=2)
        save(fig, "02_source_and_execution" if cohort == "new" else "historical_source_and_execution")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for ax, (metric, contrast, label) in zip(axes.flat[:4], (
            (*PRIMARY[0], "Source / exposure interaction (true - zero)"),
            (*PRIMARY[1], "Execution / true - zero (0% exposure)"),
            ("source_M", "exposure_interaction_true_minus_shuffle_mean", "Source / interaction (true - shuffle)"),
            ("exec_M", "true_minus_shuffle_mean_0", "Execution / true - shuffle (0% exposure)"))):
        primary = [r for r in effects if not r["pooled"] and r["structure"] == "ALL"
                   and (r["authority"], r["metric"], r["contrast"]) == ("chart", metric, contrast)]
        for i, r in enumerate(primary):
            ax.plot([r["ci95_low"], r["ci95_high"]], [i, i], color="C0")
            ax.plot(r["estimate"], i, "o", color="C0")
        ax.set(yticks=range(len(primary)), yticklabels=[r["anchor_id"] for r in primary], xlabel="Nats", title=label)
        ax.axvline(0, lw=.6, color="grey")
    chart = [r for r in branch_rows if r["authority"] == "chart"]
    anchors = sorted({r["anchor_id"] for r in chart})
    for i, branch in enumerate(BRANCHES):
        for exposure, marker in ((0, "o"), (75, "x")):
            selected = [r for r in chart if r["branch"] == branch and r["exposure"] == exposure]
            x = [anchors.index(r["anchor_id"]) + (i-2.5)*.06 for r in selected]
            axes[1, 1].scatter(x, [r["delta_l2_norm"] for r in selected], marker=marker, color=f"C{i}",
                               s=13, label=f"{branch} {exposure}%")
            axes[1, 2].scatter(x, [(r["natural_S_post"]-r["natural_S_pre"])/r["n"] for r in selected],
                               marker=marker, color=f"C{i}", s=13)
    for ax, title in zip(axes[1, 1:], ("Observed parameter update L2", "Natural strict S change (16 paired roots)")):
        ax.set_title(title)
        ax.set_xticks(range(len(anchors)), anchors, rotation=32, ha="right")
    axes[1, 1].legend(fontsize=6, ncol=2)
    save(fig, "03_controlled_updates")


def report(out, e0, effects, branch_rows):
    claims = []
    lines = ["# 单种子机制读数", "", "新训练路径使用种子 2026120711。两起点分别展示，历史路径和单步干预另列。"
             "候选偏好以自然对数为单位，正的来源差表示偏向图表诱导选集。执行差测量变更关键列举顺序的作用。",
             "", "## E0 从共同起点到第 24 步", "",
             "| 路径 | 授权 | 来源偏好变化 | 执行差变化 | 无关排序对照变化 |",
             "|---|---|---:|---:|---:|"]
    table = defaultdict(dict)
    for r in e0:
        if r["structure"] == "ALL" and r["step"] == 24:
            table[r["parent"], r["arm"], r["authority"]][r["metric"]] = r
            claims.append(dict(phase="E0", checkpoint=r["checkpoint"], authority=r["authority"], metric=r["metric"],
                contrast="step24_minus_same_start", estimate=r["delta_start"], ci95_low=r["ci95_low"],
                ci95_high=r["ci95_high"], evidence="e0_trajectories.csv"))
    for (parent, arm, auth), values in table.items():
        cells = [f"{values[m]['delta_start']:+.3f}" for m in METRICS]
        lines.append(f"| {parent}/{arm} | {auth} | " + " | ".join(cells) + " |")
    lines.extend(["", "## E1 两个预定局部量", "",
        "图表授权下，来源交互比较 75% 和 0% 曝光各自的真实优势减零优势。执行差比较 0% 曝光下真实优势与零优势。"
        "区间对四种结构内的题目重采样 10,000 次，条件为当前锚点和实际训练批次。", "",
        "| 锚点 | 指标 | 估计值 | 95% 条件区间 |", "|---|---|---:|---:|"])
    for r in effects:
        if r["authority"] != "chart" or r["structure"] != "ALL" or (r["metric"], r["contrast"]) not in PRIMARY:
            continue
        label = r["anchor_id"] if not r["pooled"] else f"两起点等权/{r['state_arm']}/{r['step']}"
        lines.append(f"| {label} | {r['metric']} | {r['estimate']:+.3f} | "
                     f"[{r['ci95_low']:+.3f}, {r['ci95_high']:+.3f}] |")
        claims.append(dict(phase="E1", checkpoint=label, authority=r["authority"], metric=r["metric"],
                           contrast=r["contrast"], estimate=r["estimate"], ci95_low=r["ci95_low"],
                           ci95_high=r["ci95_high"], evidence="e1_effects.csv"))
    chart = [r for r in branch_rows if r["authority"] == "chart"]
    replay = [r for r in chart if r["replay_status"]]
    if replay:
        lines.extend(["", "### 历史首步重放", "",
                      "| 锚点 | 冲突曝光 | 参数与优化器重放状态 |", "|---|---:|---|"])
        for r in replay:
            lines.append(f"| {r['anchor_id']} | {r['exposure']}% | {r['replay_status']} |")
    lines.extend(["", "### 自然行为核对", "",
        "每个锚点和曝光下，在相同 16 题上比较一次真实优势更新前后的严格选集正确数。"
        "零优势及四个打乱分支的相同读数列在 e1_branch_behavior.csv。",
        "", "| 锚点 | 冲突曝光 | 图表授权更新前 → 后 | 列表授权更新前 → 后 | 参数更新 L2 |",
        "|---|---:|---:|---:|---:|"])
    free_by_anchor = defaultdict(dict)
    for r in branch_rows:
        if r["branch"] == "TRUE":
            free_by_anchor[r["anchor_id"], r["exposure"]][r["authority"]] = r
    for (anchor, exposure), views in sorted(free_by_anchor.items()):
        numbers = [f"{views[a]['natural_S_pre']} → {views[a]['natural_S_post']}" for a in ("chart", "list")]
        lines.append(f"| {anchor} | {exposure}% | {numbers[0]} | {numbers[1]} | {views['chart']['delta_l2_norm']:.4g} |")
    lines.extend(["", "自由续写在 E0 每个授权固定 32 题，E1 每个授权固定 16 题。probe_free_behavior.csv 列出未知、"
        "五类行为、自然与强制续写的同题得失。e1_branch_behavior.csv 给出实际参数更新范数和自然行为前后计数。"
        "e1_effects.csv 保留四个打乱分支、两种曝光、两侧授权及结构分层。",
        "", "probe_metrics.csv 保留逐题候选质量、三个前缀的选集对数优势和序列化敏感性。"
        "probe_serialization.csv 汇总独立 32 题面板上两种序列化定义的差异与相关。"
        "以上结论限于冻结的有限候选、固定锚点和本轮训练种子。"])
    write_csv(out / "mechanism_claims.csv", claims)
    (out / "MECHANISM_REPORT_zh.md").write_text("\n".join(lines) + "\n")


def analyze(run, out=None):
    run = Path(run).resolve()
    out = Path(out) if out else run / "analysis/single_seed"
    out.mkdir(parents=True, exist_ok=True)
    states = trajectories()
    probes, updates = read_receipts(run, states)
    panels = _tables(run, out, probes.values())
    e0 = e0_rows(states, panels)
    write_csv(out / "e0_trajectories.csv", e0)
    sensitivity = {job for job, (_, _, _, step, _) in states.items() if step in (0, 24)}
    sensitivity.update(job for job in probes if job.startswith("probe/post/") and "/START/00/" in job)
    serialization(out, sensitivity)
    free = behavior(out, panels)
    effects, branch_rows = interventions(out, updates, probes, panels, free)
    plots(out, e0, effects, branch_rows)
    report(out, e0, effects, branch_rows)
    result = dict(train_seed=2026120711, new_checkpoints=42, historical_checkpoints=14,
                  post_update_checkpoints=len(probes)-len(states), e1_updates=len(updates), e1_effects=len(effects))
    save_json(out / "MECHANISM_ANALYSIS.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.run, args.out)))
