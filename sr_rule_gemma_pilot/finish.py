# Chinese report prose and full-width punctuation.
# ruff: noqa: RUF001, E501
"""Afterany CPU job. Archive verified results or clearly labelled partial diagnostics."""

import csv
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

from sr_rule_feedback.common import read, require, save, sha
from sr_rule_gemma_pilot.collect import collect, copy_relevant, table

NAME = "SR_RULE_Gemma_Pilot_Return.zip"


def schedule(root, out):
    ids = (root / "logs/submissions.txt").read_text().split()
    require(all(i.isdecimal() for i in ids), "Bad scheduler receipts")
    fmt = "JobIDRaw,JobName%50,QOS%50,State,Submit,Start,End,ElapsedRaw,TotalCPU,MaxRSS,AllocTRES%100,ExitCode,NodeList"
    p = subprocess.run(
        ["sacct", "-P", "-j", ",".join(ids), "--format=" + fmt], capture_output=True, text=True
    )
    (out / "sacct.psv").write_text(p.stdout or p.stderr)
    return list(csv.DictReader(p.stdout.splitlines(), delimiter="|"))


def partial(root, out):
    from locked import pilot

    work = root / "pilot"
    out.mkdir()
    copy_relevant(root, out)
    parts = sorted((work / "parts").glob("*.json"))
    with (out / "records.jsonl").open("x") as f:
        for p in parts:
            for row in read(p)["items"]:
                print(json.dumps(row, ensure_ascii=False), file=f)
    observed = {p.stem for p in parts}
    save(
        out / "errors.json",
        dict(
            unverified=True,
            missing=[j["key"] for j in pilot()[1] if j["key"] not in observed],
            failures=read(work / "errors.json") if (work / "errors.json").exists() else {},
        ),
    )
    return (
        f"# Gemma 预实验未通过归档验收\n\n已保存 {len(parts)} 个请求的原始分片，尚未完成全量复核。"
        "请查看 failure.log、errors.json 和 logs 内 Slurm 日志。无正式训练和 MAIN2。\n"
    )


def report(out, jobs):
    report = read(out / "review/pilot_summary.json")
    extra = read(out / "extra/summary.json")
    protocol = read(out / "pilot/protocol.json")
    lines = ["# SR-RULE 跨模型预实验", ""]
    for task, question in (("A", "决定冲突交互 H1"), ("B", "双侧反馈对照")):
        d = report["tasks"][task]
        flags = extra[task]["triggers"]
        next_step = (
            "可提交人工复核" if d["decision"] == "READY_FOR_REVIEW" else "暂停正式实验并复查"
        )
        lines.extend(
            [
                f"**{task} {question}**　{next_step}。{d['decision']}。"
                f"触发项为 {', '.join(flags) or '无'}。"
            ]
        )
    lines.extend(
        [
            "",
            "仅检验可执行性。单一训练种子 2026120711，未运行正式训练、MAIN2 或 Qwen。"
            "原始 IT 与零输出 LoRA 为共同起点和参考。历史 Qwen 从已有适配器继续训练，参考为父适配器。"
            "两模型起点不同，不据绝对分数判断架构效应。",
            "",
            f"模型 {protocol['model']}，revision `{protocol['revision']}`。"
            f"{protocol['gpu']} 单卡，FP32 eager。仅 {len(protocol['targets'])} 个解码器投影，"
            f"{protocol['parameter_count']:,} 个可训练参数。机器核验记录见 logs/preflight.json 与 pilot/protocol.json。",
            "",
            (out / "review/pilot_readout.md").read_text().split("\n", 1)[-1],
        ]
    )
    for task in "AB":
        sub = extra[task]
        lines.extend(
            [
                f"## {task} 分侧与奖励",
                "",
                f"DEV 配对 {sub['dev_pairs']} 题。来源组合 {sub['patterns']}。严格双对 {sub['both_strict']} 题。",
                "",
                "|阶段和来源|回答|目标命中|严格正确|奖励|目标对无奖|获奖目标错|",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        cells = []
        for label, d in sub["breakdown"].items():
            lines.append(
                f"|{label}|{d['n']}|{d['target']}|{d['sba']}|{d['J']}|{d['target_without_reward']}|{d['reward_without_target']}|"
            )
            for name, c in d["evidence"].items():
                cells.append(
                    f"|{label}|{name}|{c['required']}|{c['missing']}|{c['wrong']}|{c['invalid']}|{c['correct']}|"
                )
        lines.extend(
            [
                "",
                "|阶段和来源|证据|应报|缺失含未解析|数值错误|无效或重复|正确|",
                "|---|---|---:|---:|---:|---:|---:|",
                *cells,
                "",
            ]
        )
        for cell, g in sub["groups"].items():
            lines.append(
                f"- {cell} 共 {g['groups']} 组，混奖组内奖励与命中关联 {g['mixed_association']}，目标恒对仍混奖 {g['mixed_all_target']} 组。"
            )
        u = out / f"pilot/U_{task}"
        if (u / "COMMIT.json").exists():
            n = read(u / "NUMERICS.json")["numerics"]
            proof = read(u / "UPDATE.json")
            lines.extend(
                [
                    "",
                    f"U 已提交一次。有效 token {n['token_count']}，采样与回算绝对差的均值、P99、最大值分别为 "
                    f"{n['sampler_train_mean_absolute_difference']:.6g}、{n['sampler_train_p99_absolute_difference']:.6g}、{n['sampler_train_max_absolute_difference']:.6g}。"
                    f"参考最大偏差 {n['reference_max_abs']}，KL {n['kl_unweighted']}，梯度范数 {n['gradient_norm_before_clip']:.6g} → "
                    f"{n['gradient_norm_after_clip']:.6g}。参数更新范数 {proof['parameter_update_norm']:.6g}，重载 logits 最大差 {proof['reload_logits_max_abs']}。"
                    "仅在全部身份、协议和顺序一致时才可接续同任务 M50。",
                ]
            )
        else:
            lines.extend(["", "U 无已提交的更新。先查 errors.json 和各组奖励。"])
    lines.extend(
        ["", "## 成本与后续选择", "", "Slurm 统计见 sacct.psv。以下为作业分配时间，含加载和检查。"]
    )
    for row in jobs:
        if row["JobIDRaw"].isdecimal():
            lines.append(
                f"- {row['JobIDRaw']} {row['State']}，提交 {row['Submit']}，开始 {row['Start']}，分配 {row['ElapsedRaw']} 秒，CPU {row['TotalCPU']}。"
            )
    with (out / "requests.csv").open() as f:
        requests = list(csv.DictReader(f))
    timing = []
    for task in "AB":
        for phase in ("D0", "D1", "G", "P"):
            subset = [r for r in requests if r["task"] == task and r["phase"] == phase]
            if not subset:
                continue
            timing.append(
                dict(
                    task=task,
                    phase=phase,
                    tokens=sum(int(r["tokens"]) for r in subset),
                    generate_seconds=sum(float(r["generate_seconds"]) for r in subset),
                    native_seconds=sum(float(r["seconds"]) for r in subset),
                    peak_GiB=max(float(r["peak_GiB"]) for r in subset),
                )
            )
            lines.append(
                f"- {task} {phase} 纯生成 {timing[-1]['generate_seconds']:.1f} 秒，峰值 {timing[-1]['peak_GiB']:.2f} GiB。"
            )
    table(out / "actual_sampling.csv", timing)
    lines.extend(
        [
            "",
            "若 A 可行，最小 H1 对照为 A4，随后可考虑 A5 和 AB7。仅 B 可行时先考虑 B2。若仅奖励信号不足，可讨论补测冻结第二批。"
            "按一次测量估算，COST.csv 为单卡，COST_6_workers.csv 与 COST_7_workers.csv 仅为理想并行下界。"
            "未实测双卡加速，不承诺墙钟时间。所有建议均待研究者决定。",
            "",
            "## 原始样例",
            "",
        ]
    )
    seen = set()
    for line in (out / "extra/examples.jsonl").read_text().splitlines():
        x = json.loads(line)
        r = x["record"]
        tag = (x["task"], x["authority"])
        if tag in seen:
            continue
        seen.add(tag)
        lines.extend(
            [
                f"### {r['key']} / {r['draw']}，授权 {x['authority']}",
                "",
                f"目标 {r['s']['c_strict']}，来源 {r['s']['source']}，评测奖励 {r['s']['J_eval']}。",
                "",
                "~~~~text",
                r["r"]["full_text"],
                "~~~~",
                "",
            ]
        )
    lines.append(
        "其余完整证据链见 extra/examples.jsonl。以上为服务器自动汇总，原图与证据的人工复核另行进行。"
    )
    return "\n".join(lines) + "\n"


def package(out):
    target = out.parent / NAME
    files = [p for p in sorted(out.rglob("*")) if p.is_file()]
    require(
        all(not p.is_symlink() and p.suffix not in (".pt", ".safetensors", ".bin") for p in files),
        "Unexpected weight",
    )
    (out / "SHA256SUMS").write_text("".join(f"{sha(p)}  {p.relative_to(out)}\n" for p in files))
    with zipfile.ZipFile(
        target.with_suffix(".tmp"), "x", zipfile.ZIP_DEFLATED, compresslevel=5
    ) as z:
        for p in [*files, out / "SHA256SUMS"]:
            z.write(p, p.relative_to(out))
    with zipfile.ZipFile(target.with_suffix(".tmp")) as z:
        require(
            z.testzip() is None
            and all(
                hashlib.sha256(z.read(str(p.relative_to(out)))).hexdigest() == sha(p) for p in files
            ),
            "Zip integrity",
        )
    target.with_suffix(".tmp").rename(target)
    (target.parent / (NAME + ".sha256")).write_text(f"{sha(target)}  {NAME}\n")


def main(root, job):
    start = time.monotonic()
    stage = root / ("return_" + os.environ["SLURM_JOB_ID"])
    stage.mkdir()
    out = stage / "evidence"
    try:
        audits = sorted((root / "pilot").glob("audit_*/records.jsonl"))
        require(audits, "No audited output from GPU job")
        collect(audits[-1].parent, out)
        jobs = schedule(root, out)
        body = report(out, jobs)
    except Exception:
        err = traceback.format_exc()
        print(err, flush=True)
        if out.exists():
            out.rename(stage / "unfinished")
        body = partial(root, out)
        (out / "failure.log").write_text(err)
        schedule(root, out)
    (out / "PILOT_REPORT_zh.md").write_text(body)
    save(
        out / "collection.json",
        dict(
            gpu_job=job,
            cpu_job=os.environ["SLURM_JOB_ID"],
            seconds_before_zip=time.monotonic() - start,
        ),
    )
    package(out)
    print(stage / NAME, flush=True)
    if (out / "failure.log").exists():
        raise SystemExit("Diagnostic archive only")


if __name__ == "__main__":
    main(Path.cwd(), sys.argv[1])
