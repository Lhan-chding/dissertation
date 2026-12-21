"""Milestone and final reporting from committed endpoints; do not infer missing outcomes."""

from __future__ import annotations

import csv
import fcntl
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from .common import OLD, PLAN, RUN, read, require, save, sha
from .plots import plots, table
from .registry import Q
from .scheduling import scoped_jobs


def check_scope(summary, jobs, run):
    """Every missing endpoint must be an explicitly deferred, unsharded diagnostic."""
    deferred = jobs.keys() - scoped_jobs(jobs, run).keys()
    missing = {
        f"eval-{r['panel']}-{r['task']}_{r['parent']}_{r['arm']}-{r['step']:02d}-0"
        for r in summary["endpoints"]
        if r["status"] != "complete"
    }
    require(
        deferred
        and missing <= deferred
        and summary["complete_endpoints"] == 690 - len(missing)
        and summary["answers"] == 206720 - sum(int(jobs[k]["row"]["answers"]) for k in missing),
        "Unexpected omissions in scoped delivery",
    )


def claims(out):
    effects = table(out, "main2_effects")
    idx = {(r["name"], r["parent"], r["metric"]): r for r in effects}

    def point(k, p="avg", m="Q_ind"):
        return float(idx[k, p, m]["point_pp"])

    def bounds(k, p="avg", m="Q_ind", level=95):
        row = idx[k, p, m]
        return tuple(float(row[f"{side}{level}_pp"]) for side in ("lo", "hi"))

    def estimate(k, p="avg", m="Q_ind", level=95):
        if (k, p, m) not in idx:
            return "尚缺配对端点"
        low, high = bounds(k, p, m, level)
        return f"{point(k, p, m):+.2f} pp（{level}% 区间 [{low:+.2f}, {high:+.2f}]）"

    results = []
    for k in read(PLAN / "config/contrasts.json"):
        name = k["name"]
        for p in ("b0", "b1", "avg"):
            row = idx.get((name, p, "Q_ind"))
            record = dict(
                name=name,
                parent=p,
                scope="Q_ind",
                estimate=estimate(name, p),
                direction="未完成",
                chart_change_pp=None,
                chart_cost=None,
            )
            if row:
                level = 99 if name.startswith("H2_") else 95
                low, high = bounds(name, p, level=level)
                record.update(
                    direction="正向" if low > 0 else "反向" if high < 0 else "区间含零",
                    estimate=estimate(name, p, level=level),
                    chart_change_pp=point(name, p, "pC"),
                    chart_cost=int(point(name, p, "pC") < -3),
                )
            results.append(record)
    with (out / "claim_evidence.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]))
        w.writeheader()
        w.writerows(results)
    text = []

    def has(name):
        return all((name, p, "Q_ind") in idx for p in ("b0", "b1", "avg"))

    h = "H1_interaction"
    if has(h):
        positive = bounds(h)[0] > 0
        gain = point("A_M50_vs_MZERO_L") > 0
        text.append(
            f"1. 分歧与反馈的交互为 {estimate(h)}。"
            + ("支持正向调节。" if positive else "尚不能支持正向调节。")
            + ("两个起点方向相反。" if point(h, "b0") * point(h, "b1") < 0 else "")
            + ("冲突侧恢复反馈的简单效应不为正。" if not gain else "")
            + f"交互点估计与 5 pp 的差为 {point(h) - 5:+.2f} pp。"
        )
    else:
        text.append("1. 四格交互尚缺配对端点。")
    text.append(
        f"2. 相同名额下，F33 相对 MZERO_L 的任务 A 双对变化为 {estimate('A_F33_vs_MZERO_L')}，任务 B 为 {estimate('B_F33_vs_MZERO_L')}。"
    )
    both = ("H2_joint_C", "H2_joint_X")
    if all(map(has, both)):
        consistent = all(
            bounds(n, level=99)[0] > 0 and all(point(n, p) > 0 for p in ("b0", "b1")) for n in both
        )
        text.append(
            f"3. J_BI 相对 J_C 为 {estimate(both[0], level=99)}，相对 J_X 为 {estimate(both[1], level=99)}。"
            + ("两个方向均达到预设条件。" if consistent else "尚未满足双向共同优势条件。")
        )
    else:
        text.append("3. 联合分配尚缺完整端点。")
    text.append(
        f"4. 报告反馈的中窗相对早窗变化为 {estimate('B_MID_vs_EARLY')}。MZERO_L 相对 NOXKL 为 {estimate('B_MZERO_L_vs_NOXKL')}。时窗比较还包含前态和题目差异。"
    )
    text.append(
        f"5. 稀疏反馈组相对全开组的差距从 24 到 48 步在 A 变化 {estimate('A_gap_change')}，在 B 变化 {estimate('B_gap_change')}。"
    )
    for k in ("A_F62_48_vs_M50_48", "B_F61_48_vs_M50_48"):
        if has(k):
            for p in ("b0", "b1", "avg"):
                near = all(
                    -5 <= lo and hi <= 5
                    for lo, hi in (bounds(k, p, m) for m in ("Q_ind", "pC", "pX"))
                )
                text.append(
                    f"- {k} · {p} 的三项区间" + ("均落入" if near else "未全部落入") + " ±5 pp。"
                )
    text += [
        "",
        "## 哪种反馈有效",
        "",
        "下表按共同 MAIN2 根题配对，单位为百分点。双对取每根两侧命中率之积后求均值。各起点的图表代价和完整方向见 claim_evidence.csv。",
        "",
        "| 对比 | b0 | b1 | 等权 |",
        "|---|---:|---:|---:|",
    ]
    for r in results:
        if r["parent"] == "avg" and has(r["name"]):
            name = r["name"]
            text.append(
                f"| {name} | {point(name, 'b0'):+.2f} | {point(name, 'b1'):+.2f} | {point(name):+.2f} |"
            )
    text += [
        "",
        "## 哪一层行为变化",
        "",
        "A 按最终选集计分，另看证据诱导选集。B 要求完整绑定。下表分列两侧、独立双对和来源偏好，未知与其他输出保留在分母中。",
        "",
        "| 任务 | 起点 | 臂 | C 命中率 | X 命中率 | 双对率 | Bias | Sens |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(
        table(out, "main2_endpoints"),
        key=lambda r: (r["task"], r["parent"] == "avg", r["parent"], r["arm"]),
    ):
        text.append(
            f"| {r['task']} | {r['parent']} | {r['arm']} | "
            + " | ".join(f"{float(r[m]):.2%}" for m in ("pC", "pX", "Q_ind"))
            + f" | {float(r['Bias']):.3f} | {float(r['Sens']):.3f} |"
        )
    text += [
        "",
        "## 跨指令偏移何时纠正",
        "",
        "固定 DEV 的报告授权侧每步测相同 32 根题。下列依次为 0→8、8→16、16→24 步的变化，q_X 是误用图表，x_X 是采用报告。仅当后者也回升时才可描述为来源恢复。",
    ]
    for row in table(out, "dev_windows"):
        if row["arm"] in ("M50", "MZERO_L", "EARLY", "MID"):
            text.append(
                f"- {row['parent']} {row['arm']} {row['metric']} 依次变化 "
                + "、".join(
                    f"{100 * float(row['change_' + s]):+.2f}" for s in ("00_08", "08_16", "16_24")
                )
                + " pp。"
            )
    text += [
        "",
        "E1 各分支均从相同 M50 前态出发。教师强制的来源对数质量差使用 nats，自由作答使用概率，详见 e1_contrasts.csv。B 的第 6 步锚点基于旧观察选取。八种置换共享同一批回答。",
        "",
        "题目区间以四层根题配对重抽 10,000 次，仅适用于 Qwen3.5-9B、当前两条起点及固定训练种子。区间含零不证明等价。策略名额、非零优势与梯度均需分别解释。不能由这些结果推断唯一内部机制、跨模型稳定性或强化学习专属性。",
    ]
    return "\n".join(text)


def report(stage):
    out = RUN / "analysis"
    partial = stage != "FINAL"
    behavior = out / "partial" if partial else out
    summary = read(behavior / "BEHAVIOR.json")
    training = read(out / "process_status.json")
    mech = read(out / "MECHANISM_STATUS.json")
    if stage == "SCOPED":
        check_scope(summary, read(Q / "plan.json"), RUN)
    if not partial or stage == "SCOPED":
        require(
            training["complete"]
            and training["new_steps"] == 1216
            and mech["complete"]
            and summary["status"]
            == ("PARTIAL" if summary["complete_endpoints"] < 690 else "COMPLETE")
            and (partial or summary["status"] == "COMPLETE")
            and summary["main2_endpoints"] == 72
            and summary["main2_roots"] == 18432
            and summary["main2_contrasts"] == 138,
            "Missing mandatory study results",
        )
    title = ("准备阶段进度" if stage == "PREVIEW" else "阶段进展") if partial else "实验结果"
    body = claims(behavior)
    body += f"\n\n## 执行范围\n\n正式训练已提交 {training['new_steps']}/1216 步。新采样 {training['new_draws']} 条，复用 {training['reused_draws']} 条。已完成 {summary['complete_endpoints']}/690 个评估单元，其中新生成 {summary['generated']} 条、复用 {summary['reused']} 条。缺项与原始索引分别见 BEHAVIOR.json、MECHANISM_STATUS.json、runs_completed.csv 和 behavior_index.csv。\n"
    if partial:
        body += "本阶段的统计仅使用完整端点。没有填补缺失的回答或对比。\n"
    if (RUN / "SCHEDULING.json").exists():
        omitted = set(read(RUN / "SCHEDULING.json")["deferred"])
        extra = sum(
            r["status"] == "complete"
            and f"eval-{r['panel']}-{r['task']}_{r['parent']}_{r['arm']}-{r['step']:02d}-0"
            in omitted
            for r in summary["endpoints"]
        )
        body += (
            f"泛化测试已缩减。原定暂缓 {len(omitted)} 个端点。其中旧作业完成 {extra} 个。"
            "所有已完成对照均保留。详见 run/SCHEDULING.json。\n"
        )
    if stage == "SCOPED":
        title = "缩减泛化测试后的实验结果"
    name = "STATUS_zh.md" if partial else "RESULTS_REPORT_zh.md"
    (behavior / name).write_text(f"# SR-RULE 反馈{title}\n\n" + body)
    plots(behavior, behavior / "figures", out)
    dest = RUN / (f"{stage}_PROGRESS.zip" if partial else "SR_RULE_FEEDBACK_RESULTS.zip")
    tmp = dest.with_suffix(".part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as archive:

        def add(folder, prefix, patterns):
            for pattern in patterns:
                for p in sorted(folder.glob(pattern)):
                    if p.is_file():
                        archive.write(p, str(Path(prefix) / p.relative_to(folder)))

        add(behavior, "analysis", ["*.csv", "*.json", "*.md", "figures/*png", "figures/*pdf"])
        if partial:
            add(out, "analysis", ["*.csv", "*.json"])
        add(
            RUN,
            "run",
            [
                "*.json",
                "asset_checks.csv",
                "audit/*.csv",
                "queue/plan.json",
                "queue/submissions/*.json",
                "queue/failed/*.json",
                "queue/failures/*.json",
                "queue/done/replay*.json",
                "queue/workers/*.json",
                "training_design/manifest.json",
                "panels/manifest.json",
                "mechanism/manifest.json",
            ],
        )
        add(
            PLAN,
            PLAN.name,
            ["SHA256SUMS", "*.md", "tools/*.py", "config/*", "baseline/*", "evidence/*.md"],
        )
        add(Path(__file__).parent, "sr_rule_feedback", ["*.py", "*.md", "*.sh"])
        add(
            OLD / "analysis/single_seed",
            "historical",
            [
                "endpoint_panels.csv",
                "contrasts.csv",
                "probe_free_behavior.csv",
                "training_dynamics.csv",
            ],
        )
    os.replace(tmp, dest)
    save(
        dest.with_suffix(".receipt.json"),
        dict(stage=stage, sha256=sha(dest), bytes=dest.stat().st_size),
    )
    print(dest, flush=True)


def main():
    stage = sys.argv[1]
    require(stage in ("P2", "FINAL", "PREVIEW", "SCOPED"), "Unknown milestone")
    with (Q / "report.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for module, args in [
            ("process", ["--workers", "4"]),
            ("behavior", [] if stage == "FINAL" else ["--partial"]),
            ("mechanism", ["summarize"]),
        ]:
            subprocess.run(
                [sys.executable, "-B", "-m", "sr_rule_feedback." + module, *args], check=True
            )
        report(stage)


if __name__ == "__main__":
    main()
