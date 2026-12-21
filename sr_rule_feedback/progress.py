"""Report only durable completions; keep reused responses separate from generation."""

import fcntl
import os
import subprocess
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from statistics import median

from .common import RUN, read, save
from .registry import Q
from .scheduling import scoped_jobs
from .submit import QOS

ZONE = timezone(timedelta(hours=8))


def update(jobs, done, failed, *, force=False):
    dest = RUN / "STATUS_zh.md"
    if not force and dest.exists() and time.time() - dest.stat().st_mtime < 180:
        return
    with (Q / "status.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (RUN / "SCHEDULING.json").exists():
            jobs = scoped_jobs(read(Q / "plan.json"), RUN)
            done, failed = done & jobs.keys(), failed & jobs.keys()
        counts = Counter(jobs[k]["op"] for k in done)
        planned = Counter(j["op"] for j in jobs.values())
        data = read(RUN / "ASSET_AUDIT.json")
        totals = Counter()
        timings = []
        # Small counters survive restarts. No token log or weight file is scanned here.
        ledger = Q / "accounting.json"
        cached = read(ledger) if ledger.exists() else {}
        for name in sorted(done):
            if name not in cached:
                m = read(Q / "done" / (name + ".json"))
                j, result = jobs[name], m["result"]
                entry = {
                    k: result[k] for k in ("n_generated", "n_reused", "candidates") if k in result
                }
                if j["op"] == "train":
                    arm, first, last = j["args"]
                    entry["seconds"] = (m["end"] - m["start"]) / (last - first + 1)
                    for s in range(first, last + 1):
                        u = read(RUN / "paths" / arm / f"step-{s:03d}" / "UPDATE.json")
                        for key in ("original_draws", "historical_draws"):
                            entry[key] = entry.get(key, 0) + u[key]
                cached[name] = entry
            totals.update(cached[name])
            if "seconds" in cached[name]:
                timings.append(cached[name]["seconds"])
        save(ledger, cached)
        lines = [
            "# SR-RULE 反馈实验进度",
            "",
            datetime.now(ZONE).strftime("%Y-%m-%d %H:%M 新加坡时间"),
            "",
            f"旧档复核已通过。核对 {data['train_answers']:,} 条训练回答、{data['behavior']:,} 条行为回答和 5 个预设对比。历史记录与新生成分开计算。",
            "",
            "| 工作 | 已完成 | 计划 | 剩余 |",
            "|---|---:|---:|---:|",
        ]
        for op, label in (
            ("replay", "真实首批回放"),
            ("train", "正式训练更新"),
            ("restore", "历史状态恢复段"),
            ("update", "E1 影子更新"),
            ("e0", "E0 探针"),
            ("e1", "E1 测量"),
            ("eval", "自由评估分片"),
        ):
            mult = 2 if op == "train" else 1
            a, b = counts[op] * mult, planned[op] * mult
            lines.append(f"| {label} | {a} | {b} | {b - a} |")
        retry_count = len(list((Q / "failures").glob("*.json")))
        lines += [
            "",
            f"训练新生成 {totals['original_draws']:,} 条，复用 {totals['historical_draws']:,} 条。自由评估新生成 {totals['n_generated']:,} 条，复用 {totals['n_reused']:,} 条。教师强制候选 {totals['candidates']:,} 条。",
            "",
            "训练按完成的两步任务统计。中断后从最新单步 COMMIT 和完整 G8 缓存恢复。评估按已持久化的请求键续跑。",
            f"技术失败记录 {retry_count} 次，重试后隔离 {len(failed)} 项。",
        ]
        if (RUN / "SCHEDULING.json").exists():
            omitted = read(RUN / "SCHEDULING.json")["deferred"]
            extra = sum((Q / "done" / f"{k}.json").exists() for k in omitted)
            lines.append(
                f"按调整后范围统计。另有 {extra} 个已完成对照。暂缓 {len(omitted) - extra} 个。"
            )
        if failed:
            lines.extend(["", *(f"- {k}" for k in sorted(failed))])
        if timings:
            per = median(timings)
            left = 1216 - counts["train"] * 2
            lines += [
                "",
                f"已完成训练段的每步耗时中位数为 {per / 60:.1f} 分钟。剩余训练约 {left * per / 3600:.1f} 个双卡作业小时，未计排队、评测、影子更新和恢复。",
            ]
        else:
            lines += ["", "尚无已提交的新训练段，暂不估计全程耗时。"]
        active = []
        for f in (Q / "workers").glob("*.json"):
            m = read(f)
            if time.time() - m["time"] < 150:
                active.extend(f"- {m['job']} · {key}" for key in m["active"])
        if active:
            lines += ["", "## 最近 150 秒内的工作进程", "", *active]
        tmp = dest.with_suffix(".tmp")
        tmp.write_text("\n".join(lines) + "\n")
        tmp.replace(dest)


def schedule(stage):
    """Start one CPU-only aggregation per milestone. No GPU waits for the report."""
    target = RUN / f"{stage}_DELIVERY.json"
    with (Q / "delivery.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if target.exists():
            return
        cmd = [
            "sbatch",
            "--parsable",
            "--account=rose",
            "--partition=cluster02",
            "--qos=" + QOS,
            "--job-name=lhan-srrf-report-" + stage,
            "--cpus-per-task=4",
            "--mem=12G",
            "--time=04:00:00",
            "--output=" + str(RUN / "logs/%x-%j.log"),
            "--chdir=" + str(RUN.parent),
            "sr_rule_feedback/launch.sh",
            "delivery",
            stage,
        ]
        clean = {
            k: v
            for k, v in os.environ.items()
            if not k.startswith("SLURM_") and k != "CUDA_VISIBLE_DEVICES"
        }
        proc = subprocess.run(cmd, capture_output=True, text=True, env=clean)
        if proc.returncode:
            print(proc.stderr, flush=True)
            return
        save(target, dict(job=proc.stdout.strip().split(";")[0], cmd=cmd), immutable=True)


if __name__ == "__main__":
    update(
        read(Q / "plan.json"),
        {f.stem for f in (Q / "done").glob("*.json")},
        {f.stem for f in (Q / "failed").glob("*.json")},
        force=True,
    )
    print((RUN / "STATUS_zh.md").read_text())
