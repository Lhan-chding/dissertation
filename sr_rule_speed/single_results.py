"""Analyze the complete fixed-seed behavioral study from frozen endpoint receipts."""
import argparse
import csv
import json
import os
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

import numpy as np

from sr_rule_mechanism.runtime.analysis import CONTRASTS, summarize_endpoint, write_csv
from sr_rule_mechanism.runtime.delivery import training_tables
from sr_rule_mechanism.runtime.evaluation_panels import sha
from sr_rule_mechanism.runtime.probe_analysis import interval_weights
from sr_rule_speed import activation


SEED = 2026120711
PARENTS = ("b0", "b1")
ARMS = {"A_TIES": ("ALIGN", "PLACEBO", "C100", "M50", "MZERO_L"),
        "B_VALUES": ("C100", "M50", "MZERO_L")}
ENDPOINT_KEYS = ("task", "parent", "replicate", "arm", "step")


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def selected_matrix(bundle):
    rows = [r for r in activation.read(bundle / "config/run_matrix.json") if r["replicate"] == 1]
    expected = {(task, parent, arm, SEED) for task, arms in ARMS.items()
                for parent in PARENTS for arm in arms}
    if len(rows) != len(expected) or {(r["task"], r["parent"], r["arm"], r["train_seed"])
                                      for r in rows} != expected:
        raise ValueError("Incomplete fixed-seed training matrix")
    return rows


def endpoints(matrix):
    for task in ARMS:
        for parent in PARENTS:
            yield dict(task=task, parent=parent, arm="START", replicate=0, step=0)
    for item in matrix:
        for step in (2, 8, 16, 24):
            yield dict(task=item["task"], parent=item["parent"], arm=item["arm"], replicate=1, step=step)


def read_results(run, freeze, matrix):
    design = run / "evaluation/freeze"
    manifest = activation.read(design / "FREEZE.json")
    if manifest != freeze["evaluation_manifest"] or any(
        sha(design / name) != manifest["files"][name] for name in ("requests.jsonl", "transfer_roots.json")
    ):
        raise ValueError("Evaluation request design differs from freeze")
    design_hash = sha(design / "FREEZE.json")
    panels, roots, states, receipts = [], [], [], []
    for ep in endpoints(matrix):
        cell = "{task}/{parent}/r{replicate}/{arm}".format(**ep)
        step = ep["step"]
        folder = run / "evaluation" / cell / f"{step:02d}"
        receipt = folder / "RECEIPT.json"
        marker = activation.read(receipt)
        state = freeze["bindings_sha256"]
        if step:
            checkpoint = activation.read(run / "paths" / cell / f"step-{step:03d}/COMMIT.json")
            if checkpoint["step"] != step or any(checkpoint["identity"][k] != ep[k] for k in ep if k != "step"):
                raise ValueError(f"Checkpoint identity differs for {cell} step {step}")
            state = checkpoint["state_sha256"]
        if marker["endpoint"] != dict(ep, state_binding=state, design_sha256=design_hash):
            raise ValueError(f"Endpoint identity differs at {receipt}")
        a, b, c = summarize_endpoint(folder, design)
        panels.extend(a)
        roots.extend(b)
        states.extend(c)
        receipts.append(dict(ep, count=marker["count"], receipt_sha256=sha(receipt)))
    return panels, roots, states, receipts


def endpoint_summary(roots):
    """Keep disjoint SWAPS edges separate; average other panel metrics over roots."""
    grouped = defaultdict(list)
    for row in roots:
        group = tuple(row[k] for k in (*ENDPOINT_KEYS, "panel"))
        grouped[group, row.get("before", ""), row.get("after", "")].append(row)
    output = []
    for (group, before, after), rows in sorted(grouped.items()):
        result = dict(zip((*ENDPOINT_KEYS, "panel"), group), before=before, after=after, roots=len(rows))
        exclude = {*result, "root_id", "stratum"}
        for key in sorted(rows[0].keys() - exclude):
            result[key] = mean(r[key] for r in rows)
        output.append(result)
    return output


def transitions(states):
    lookup = {(r["task"], r["parent"], r["arm"], r["root_id"], r["draw"]): r["state"]
              for r in states if r["panel"] == "AUTH_MAIN" and r["step"] == 24}
    counts = Counter()
    for task, _, _, left, right in CONTRASTS:
        for (t, parent, arm, root, draw), value in lookup.items():
            if (t, arm) == (task, left):
                counts[task, parent, left, right, lookup[task, parent, right, root, draw], value] += 1
    for task, _, _, left, right in CONTRASTS:
        for parent in PARENTS:
            n = sum(counts[task, parent, left, right, a, b] for a in range(4) for b in range(4))
            if n != 1024:
                raise ValueError("Incomplete paired arm transitions")
            for a in range(4):
                for b in range(4):
                    yield dict(task=task, parent=parent, replicate=1, left=left, right=right,
                               right_state=a, left_state=b, draws=counts[task, parent, left, right, a, b])


def comparisons():
    yield from CONTRASTS
    for task, arms in ARMS.items():
        yield task, "AUTH_MAIN", "chart", "M50", "C100"
        yield task, "RETENTION", "retention_SBA", "M50", "C100"
        for arm in arms:
            yield task, "RETENTION", "retention_SBA", arm, "START"
        for arm in ("C100", "MZERO_L"):
            yield task, "AUTH_MAIN", "Q_pair", "M50", arm


def fixed_contrasts(roots):
    """Draw the same sampled roots for both fixed parents and both arms."""
    grouped = defaultdict(dict)
    for row in roots:
        if row["step"] in (0, 24) and row["panel"] in ("AUTH_MAIN", "RETENTION"):
            target = grouped[row["task"], row["panel"], row["parent"], row["arm"]]
            root = row["stratum"], row["root_id"]
            if root in target:
                raise ValueError("Duplicated terminal root")
            target[root] = row
    weights = lru_cache(maxsize=4)(interval_weights)
    results = []
    for i, (task, panel, metric, left, right) in enumerate(comparisons(), start=1):
        paired = [(grouped[task, panel, p, left], grouped[task, panel, p, right]) for p in PARENTS]
        keys = sorted(paired[0][0])
        if len(keys) != (256 if panel == "AUTH_MAIN" else 128) or any(
            set(keys) != side.keys() for pair in paired for side in pair
        ):
            raise ValueError(f"Incomplete paired roots for {task} {panel} {left} and {right}")
        diffs = np.array([[a[k][metric] - b[k][metric] for a, b in paired] for k in keys])
        vals = np.column_stack((diffs, diffs.mean(axis=1)))
        boot = weights(tuple(st for st, _ in keys)) @ vals
        bounds = np.quantile(boot, [.025, .975, .005, .995], axis=0)
        for j, parent in enumerate((*PARENTS, "equal_parents")):
            lo, hi, lo99, hi99 = map(float, bounds[:, j])
            results.append(dict(contrast_id=i, registered=i <= len(CONTRASTS), primary=i == 2,
                task=task, panel=panel, metric=metric, left=left, right=right, parent=parent,
                train_seed=SEED, roots=len(keys), difference=float(vals[:, j].mean()),
                ci95_low=lo, ci95_high=hi, ci99_low=lo99, ci99_high=hi99))
    return results


def claims(results):
    for r in results:
        lo, hi = r["ci95_low"], r["ci95_high"]
        threshold = .05 if r["registered"] else -.03 if r["metric"] in ("chart", "retention_SBA") else None
        yield dict(r, status="正向" if lo > 0 else "负向" if hi < 0 else "方向未定",
                   reference=threshold, reference_status="" if threshold is None else (
                       "区间完全高于参考界" if lo > threshold else "区间完全低于参考界" if hi < threshold else "区间含参考界"),
                   scope="固定两起点各一个训练种子，结构内配对题目区间", evidence="contrasts.csv, root_metrics.csv")


def figures(bundle, out, summaries, results, changes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    def save(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}", dpi=160, bbox_inches="tight")
        plt.close(fig)

    colors = dict(zip(ARMS["A_TIES"], ("#777777", "#a47638", "#385b92", "#167568", "#ab4560")))
    hist = bundle / "reference/historical_findings"
    source = [r for r in read_csv(hist / "mechanism_plane_check.csv") if r["mode"] == "strict"]
    bars = [r for r in read_csv(hist / "five_behavior_states_all_valid_choices.csv") if r["mode"] == "strict"]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for p in sorted({r["start"] for r in source}):
        for arm in ("T0", "T1"):
            pts = sorted((int(r["step"]), float(r["S_native"]) / int(r["n_audit"]))
                         for r in source if r["start"] == p and r["arm"] in (arm, "START"))
            axs[0].plot(*zip(*pts), marker="o", label=f"{p} / {arm}")
    axs[0].legend(fontsize="small")
    axs[0].set(xlabel="Optimizer update", ylabel="Strict selected-set accuracy", ylim=(0, 1))
    labels = ("START", "T0", "T1")
    counts = Counter({(r["arm"], r["behavior_class"]): int(r["n"]) for r in bars})
    bottom = np.zeros(3)
    for state in sorted({r["behavior_class"] for r in bars}):
        values = np.array([counts[arm, state] / 512 for arm in labels])
        axs[1].bar(labels, values, bottom=bottom, label=state.replace("_", " "))
        bottom += values
    if not np.allclose(bottom, 1):
        raise ValueError("Incomplete historical assigned-draw distribution")
    axs[1].set(ylabel="Fraction of assigned draws", ylim=(0, 1.01))
    axs[1].legend(fontsize="xx-small", bbox_to_anchor=(1, 1))
    save(fig, "01_historical_SATDOSE")

    lookup = {(r["task"], r["parent"], r["arm"], r["panel"]): r for r in summaries if r["step"] == 24}
    for task, filename in (("A_TIES", "04_task_A_coverage"), ("B_VALUES", "05_task_B_scope")):
        metrics = [("AUTH_MAIN", "chart"), ("AUTH_MAIN", "alternate"), ("AUTH_MAIN", "Q_ind")]
        if task == "B_VALUES":
            metrics = [("AUTH_MAIN", "Q_ind"), ("OOD_STRUCTURE", "Q_ind"), ("TRANSFER", "Q_ind")]
        fig, axs = plt.subplots(1, 3, figsize=(10, 3.5), layout="constrained", sharey=True)
        arms = ARMS[task]
        for ax, (panel, metric) in zip(axs, metrics):
            for idx, arm in enumerate(arms):
                for p, offset, mark in (("b0", -.1, "o"), ("b1", .1, "x")):
                    ax.scatter(idx+offset, lookup[task, p, arm, panel][metric], marker=mark, color=colors[arm])
            ax.set_xticks(range(len(arms)), arms, rotation=30, ha="right")
            ax.set(title=f"{panel} / {metric}", ylim=(-.035, 1.035))
        axs[0].set_ylabel("Fraction of assigned roots")
        axs[-1].legend(handles=[Line2D([], [], color="#555", ls="", marker=m, label=p)
                                for p, m in zip(PARENTS, ("o", "x"))], fontsize="small")
        save(fig, filename)

    td = defaultdict(list)
    for r in read_csv(out / "training_dynamics.csv"):
        td[r["task"], r["parent"], r["arm"]].append((int(r["step"]), float(r["d_effective"])))
    fig, axs = plt.subplots(2, 2, figsize=(9, 6), layout="constrained", sharex=True, sharey=True)
    for i, task in enumerate(ARMS):
        for j, parent in enumerate(PARENTS):
            for arm in ARMS[task]:
                axs[i, j].plot(*zip(*sorted(td[task, parent, arm])), color=colors[arm], label=arm)
            axs[i, j].set(title=f"{task} / {parent}", xlabel="Optimizer update", ylabel="Effective d")
            axs[i, j].legend(fontsize="x-small")
    save(fig, "training_feedback")

    fig, axs = plt.subplots(1, 2, figsize=(10, 4), layout="constrained", sharey=True)
    for ax, parent in zip(axs, PARENTS):
        selected = [r for r in results if r["registered"] and r["parent"] == parent]
        for i, r in enumerate(selected):
            ax.plot([100*r["ci95_low"], 100*r["ci95_high"]], [i, i], color="#44637a")
            ax.scatter(100*r["difference"], i, color="#185c59")
        ax.set_yticks(range(len(selected)), [f"{r['task'][0]} {r['metric']} {r['left']} − {r['right']}" for r in selected])
        ax.axvline(0, lw=.8, color="#777")
        ax.set(xlabel="Difference (percentage points), root 95% CI", title=parent)
    axs[0].invert_yaxis()
    save(fig, "paired_contrasts")

    fig, axs = plt.subplots(2, 5, figsize=(12, 5), layout="constrained", sharex=True, sharey=True)
    for j, (task, _, _, left, right) in enumerate(CONTRASTS):
        for i, parent in enumerate(PARENTS):
            arr = np.zeros((4, 4), dtype=int)
            for r in changes:
                if (r["task"], r["parent"], r["left"], r["right"]) == (task, parent, left, right):
                    arr[r["right_state"], r["left_state"]] = r["draws"]
            ax = axs[i, j]
            ax.imshow(arr / 1024, cmap="Blues", vmin=0, vmax=1)
            for a, b in np.ndindex(4, 4):
                ax.text(b, a, str(arr[a, b]), ha="center", va="center", fontsize=7,
                        color="white" if arr[a, b] > 540 else "#172236")
            ax.set_xticks(range(4), ("0", "A", "C", "CA"))
            ax.set_yticks(range(4), ("0", "A", "C", "CA"))
            ax.set_title(f"{task[0]} / {parent}", fontsize=9)
            ax.set(xlabel=left, ylabel=right)
    save(fig, "paired_state_transitions")


def report(out, results, summaries, count):
    records = [r for r in results if r["registered"]]
    lines = ["# 单个训练种子的行为评估", "",
             f"两种任务各从 b0、b1 出发，16 条训练路径均到第 24 步。68 个端点共完成 {count:,} 条自由生成。"
             "所有比例包含分配给模型的未知和无效回答。", "",
             "## 五项预定比较", "",
             "差值以百分点计，括号为固定训练路径下按结构配对重采样题目的 95% 区间。"
             "b0、b1 等权，每次在两个起点共用同一批题。99% 敏感性区间见 contrasts.csv。"
             "每个起点使用训练种子 2026120711，跨训练种子的稳定性仍未知。", "",
             "| 任务 | 指标 | 比较 | b0 | b1 | 两起点等权 |", "|---|---|---|---:|---:|---:|"]
    def estimate(r):
        return f"{100*r['difference']:+.2f} [{100*r['ci95_low']:+.2f}, {100*r['ci95_high']:+.2f}]"
    for i in range(1, 6):
        group = [r for r in records if r["contrast_id"] == i]
        r = group[0]
        lines.append(f"| {r['task']} | {r['metric']} | {r['left']} − {r['right']} | " +
                     " | ".join(estimate(v) for v in group) + " |")
    primary = next(r for r in records if r["primary"] and r["parent"] == "equal_parents")
    lines += ["", f"唯一主比较是任务 A 的 M50 − C100。两起点等权的同题双对差值为 {estimate(primary)} 个百分点。"
              "Q_ind 先在同一题上相乘两种授权各自四次采样的成功比例，再对题目取均值。"
              "Q_pair 则用对应抽样编号的同题双对频率。", "",
              "## 全面板端点", "", "下表列出共同起点和所有第 24 步路径，单位为百分比。"
              "任务 A 的另一授权为列表，任务 B 为报告。保持率是原图表协议上选集、绑定和答案同时正确的比例。"
              "迁移率是当前路径直接测试另一任务冻结题目的 Q_ind，空格表示该臂没有分配迁移评估。", "",
              "| 任务 | 起点 | 臂 | 图表 | 另一授权 | Q_ind | Q_pair | 保持 | 结构 OOD 双对 | 跨任务双对 |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    look = {(r["task"], r["parent"], r["arm"], r["panel"]): r for r in summaries if r["step"] in (0, 24)}
    for task, arms in ARMS.items():
        for parent in PARENTS:
            for arm in ("START", *arms):
                def get(panel, metric):
                    r = look.get((task, parent, arm, panel))
                    return "" if r is None else f"{100*r[metric]:.2f}"
                entries = [get("AUTH_MAIN", m) for m in ("chart", "alternate", "Q_ind", "Q_pair")]
                entries.extend((get("RETENTION", "retention_SBA"), get("OOD_STRUCTURE", "Q_ind"), get("TRANSFER", "Q_ind")))
                lines.append("| " + " | ".join((task, parent, arm, *entries)) + " |")
    lines += ["", "## 同题双对与单侧代价", "",
              "以下给出 M50 − C100 在两个起点的配对差值及题目条件 95% 区间，单位为百分点。", "",
              "| 任务 | 指标 | b0 | b1 |", "|---|---|---:|---:|"]
    interpretation = []
    for task in ARMS:
        for metric in ("Q_ind", "chart", "retention_SBA"):
            pair = [r for r in results if (r["task"], r["metric"], r["left"], r["right"]) ==
                    (task, metric, "M50", "C100") and r["parent"] in PARENTS]
            lines.append(f"| {task} | {metric} | " + " | ".join(estimate(r) for r in pair) + " |")
        primary_task = [r for r in results if (r["task"], r["metric"], r["left"], r["right"]) ==
                        (task, "Q_ind", "M50", "C100") and r["parent"] in PARENTS]
        if all(r["difference"] > 0 for r in primary_task):
            conclusion = "两个起点的同题双对点估计均提高"
        elif all(r["difference"] < 0 for r in primary_task):
            conclusion = "两个起点的同题双对点估计均下降"
        else:
            conclusion = "两个起点的同题双对没有一致的增减方向"
        interpretation.append(f"任务 {task[0]} 中，{conclusion}。")
    lines += ["", "".join(interpretation), "",
              "预设有意义改善参考为 +5 个百分点，图表和保持参考界为 −3 个百分点。"
              "各起点和等权结果的区间相对参考界的位置列在 evaluation_claims.csv。", "",
              "逐面板与分结构读数见 endpoint_panels.csv，包括措辞改写、输出字段顺序遵循率、"
              "不同结构的泛化、逐侧 S/B/A、未知数、结束原因和生成长度。endpoint_summary.csv 汇总"
              "DEV 第 2、8、16 步、完整起点和第 24 步，按相关及无关干预分别列出反事实变化。", "",
              "逐题双对、四状态和逐抽样跨臂转移见 root_metrics.csv、paired_states.csv、joint_transitions.csv。"
              "四状态的编码依次为 0 两侧都错、1 仅另一授权正确、2 仅图表正确、3 两侧都对。"
              "机制和单步干预见同目录 MECHANISM_REPORT_zh.md。", ""]
    (out / "EVALUATION_REPORT_zh.md").write_text("\n".join(lines))


def analyze(run, out=None):
    run = Path(run).resolve()
    out = Path(out) if out else run / "analysis/single_seed"
    out.mkdir(parents=True, exist_ok=True)
    freeze = activation.verify_run(run)
    bundle = Path(freeze["bundle"])
    matrix = selected_matrix(bundle)
    panels, roots, states, receipts = read_results(run, freeze, matrix)
    summaries = endpoint_summary(roots)
    results = fixed_contrasts(roots)
    changes = list(transitions(states))
    count = sum(r["count"] for r in receipts)
    record = dict(status="COMPLETE_EVALUATION_ANALYSIS", train_seed=SEED, fixed_parents=list(PARENTS),
                  formal_paths=len(matrix), endpoints=len(receipts), evaluation_responses=count,
                  registered_comparisons=len(CONTRASTS), bootstrap_draws=10000, bootstrap_seed=2026120791,
                  intervals="paired stratified roots conditional on the fixed trained paths",
                  source_endpoints=receipts)
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        training_tables(run, matrix, stage)
        for name, data in (("endpoint_panels", panels), ("root_metrics", roots), ("paired_states", states),
                           ("endpoint_summary", summaries), ("joint_transitions", changes),
                           ("contrasts", results), ("evaluation_claims", claims(results))):
            write_csv(stage / f"{name}.csv", data)
        figures(bundle, stage, summaries, results, changes)
        report(stage, results, summaries, count)
        receipt = stage / "EVALUATION_ANALYSIS.json"
        receipt.write_text(json.dumps(record, indent=2) + "\n")
        for f in sorted(stage.iterdir()):
            if f != receipt:
                os.replace(f, out / f.name)
        os.replace(receipt, out / receipt.name)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    print(json.dumps(analyze(args.run, args.out), ensure_ascii=False))
