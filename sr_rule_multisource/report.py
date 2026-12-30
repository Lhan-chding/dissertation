"""Read the frozen B3 pilot once per response and audit both offline masks."""

# ruff: noqa: RUF001  -- Chinese punctuation in the experiment report.
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

BITS = (
    "json_valid",
    "S",
    "B",
    "A",
    "target",
    "J_eval",
    "J_train",
    "exact_final",
    "binding_sum_hit",
)
PANELS = {"dev0": "dev", "pair0": "dev_pair", "g8_shadow": "train"}
SUMMARY = "PILOT_zh.md"


def _rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def _write(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )


def _official(kit, out, tmp):
    # The kit uses absolute imports like "metrics". Isolate it from other runs.
    dev, pair, g8 = (out / f"{name}.jsonl" for name in PANELS)
    jobs = {
        "dev0": ("pilot", "--scores", dev, "--pair-scores", pair),
        "dev0_pairs": (
            "pair_readout",
            "--panel",
            "data/dev.jsonl",
            "--scores",
            dev,
            "--arms",
            "START",
            "M50",
            "--draws",
            "1",
        ),
        "g8_shadow": ("signals", "--records", g8, "--steps", "1"),
        "g8_edges": ("edges", "--records", g8, "--steps", "1"),
    }
    for name, (script, *args) in jobs.items():
        subprocess.run(
            [sys.executable, "-B", f"{script}.py", *args, "--out", tmp / f"{name}.json"],
            cwd=kit,
            check=True,
        )


def _load(kit, out, name):
    panel = {r["key"]: r for r in _rows(kit / "data" / f"{PANELS[name]}.jsonl")}
    for row in _rows(out / f"{name}.jsonl"):
        ref = panel[row["key"]]
        if any(row[k] != ref[k] for k in ("root_id", "order", "authority", "variant")):
            raise ValueError(f"Mislabelled score {row['key']}")
        if any(type(row[k]) is not int or row[k] not in (0, 1) for k in BITS):
            raise ValueError("Bad score bit")
        if (
            type(row["completion_token_count"]) is not int
            or not 1 <= row["completion_token_count"] <= 1536
        ):
            raise ValueError("Invalid output length")
        yield row


def _counterfactual(rows):
    paired = defaultdict(dict)
    groups = defaultdict(list)
    for row in rows:
        if row["mode"] != "counterfactual_mask":
            raise ValueError("Expected offline masks")
        paired[row["key"], row["draw"]][row["arm"]] = row
        groups[row["arm"], row["key"]].append(row)
    if len(paired) != 128 or len(groups) != 32:
        raise ValueError("Expected 16 complete G8 groups under two masks")
    fields = (
        *BITS,
        "full_text",
        "finish_reason",
        "completion_token_count",
        "truncated",
        "source",
        "matches",
        "group_seed",
        "adv_raw",
        "F",
        "h_replay",
        "projections",
    )
    for pair in paired.values():
        if set(pair) != {"ONE", "BI"} or any(
            pair["ONE"].get(k) != pair["BI"].get(k) for k in fields
        ):
            raise ValueError("Offline masks do not share identical draws and scores")

    counts = defaultdict(Counter)
    for (arm, key), group in groups.items():
        first = group[0]
        keep = first["policy_keep"]
        j = sum(r["J_train"] for r in group)
        t = sum(r["target"] for r in group)
        f = 8 * sum(r["J_train"] * r["target"] for r in group) - j * t
        if any(r["F"] != f for r in group):
            raise ValueError(f"Incorrect reward association at {key}")
        mixed = int(0 < j < 8)
        for label in (arm, f"{arm}/{first['variant']}/{first['authority']}"):
            counts[label].update(
                groups=1,
                all_zero=int(j == 0),
                all_one=int(j == 8),
                mixed=mixed,
                open=keep,
                active=keep * mixed,
                positive=int(f > 0),
                active_positive=keep * int(f > 0),
            )
    unique = [dict(pair["ONE"], arm="START") for pair in paired.values()]
    replay = defaultdict(Counter)
    for r in unique:
        if r["variant"] == "H" and r["authority"] in ("R", "T"):
            scores = [r["h_replay"][k] for k in ("original", "swapped", "d3")]
            mismatch = any(s[k] != r[k] for s in scores for k in ("c_strict", "J_train", "J_eval"))
            replay[r["authority"]].update(n=1, disagreements=int(mismatch))
    if any(s["disagreements"] for s in replay.values()):
        raise ValueError("H native replay disagreement")
    return unique, counts, replay


def _failure(row, reward):
    if not row["target"]:
        return "binding"
    if not row["A"]:
        return "answer"
    if not row[reward]:
        return "certificate_or_completion"
    return None


def _diagnostics(kit, out, tmp):
    g8, groups, replay = _counterfactual(_load(kit, out, "g8_shadow"))
    buckets = defaultdict(list)
    examples = {}
    for panel, rows in (
        ("DEV", _load(kit, out, "dev0")),
        ("PAIR", _load(kit, out, "pair0")),
        ("G8", g8),
    ):
        for row in rows:
            label = "/".join((panel, row["arm"], row["variant"], row["authority"]))
            buckets[label].append(row)
            kind = _failure(row, "J_train" if panel == "G8" else "J_eval")
            if kind:
                keys = ("key", "draw", "source", "matches", "finish_reason", "full_text", *BITS)
                examples.setdefault(label, {}).setdefault(kind, {k: row[k] for k in keys})
    stats, flags = {}, []
    for label, rows in sorted(buckets.items()):
        n = len(rows)
        counts = {k: sum(r[k] for r in rows) for k in (*BITS, "truncated")}
        stats[label] = dict(
            n=n,
            counts=counts,
            sources=Counter(r["source"] for r in rows),
            mean_tokens=sum(r["completion_token_count"] for r in rows) / n,
        )
        if label.startswith("DEV/") and (counts["json_valid"] < 24 or counts["truncated"] >= 4):
            flags.append(label)
    _write(tmp / "failure_examples.json", examples)
    diagnostics = dict(
        unique_draws=dict(DEV=192, PAIR=64, G8=len(g8)),
        scores=stats,
        groups=groups,
        h_replay=replay,
        review_required=flags,
    )
    _write(tmp / "diagnostics.json", diagnostics)
    return diagnostics


def _summary(dev, diag):
    lines = [
        "# 三来源预实验 · Qwen3.5-9B",
        "",
        "共 384 条回答。双源和三源 DEV 使用相同的 32 道底题，每个授权各抽一次。"
        "C 表示图表，R 和 T 表示两份文字报告。命中要求全部绑定匹配。"
        "Q₃ 统计同题三次都命中，Q_RT 统计两次报告授权都命中。",
        "",
        "| 冻结模型 | C | R | T | Q₃ | Q_RT | 三次 J_eval 都通过 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("START", "M50"):
        data = dev[arm]
        scores = [data[k] for k in ("pC", "pR", "pT", "Q3", "Q_RT", "Q3_J")]
        lines.append(
            f"| {arm} | " + " | ".join(f"{round(x * 32)}/32 ({x:.1%})" for x in scores) + " |"
        )
    lines += [
        "",
        "## M50 从双源转到三源",
        "",
        "| 同题命中 | 双源 | 三源 | 新增命中 | 丢失命中 |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, stats in dev["paired_M50"].items():
        lines.append(
            f"| {name} | {stats['D2']:.1%} | {stats['D3']:.1%} | "
            f"{stats['gain_n']} | {stats['lost_n']} |"
        )
    lines += [
        "",
        "CR 要求同一题在 C、R 两次授权下都命中。以下错选计数按实际授权分行，每行 32 条。",
        "",
        "| 模型 | 授权 | 选 C | 选 R | 选 T | 混合 | 其他 | 无效 | JSON 有效 | 截断 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ("START", "M50"):
        for role in "CRT":
            row = diag["scores"][f"DEV/{arm}/D3/{role}"]
            nums = [row["sources"][k] for k in ("C", "R", "T", "MIXED", "OTHER", "INVALID")]
            nums += [row["counts"][k] for k in ("json_valid", "truncated")]
            lines.append(f"| {arm} | {role} | " + " | ".join(map(str, nums)) + " |")
    lines += [
        "",
        "按 R、T 前后顺序分层的矩阵见 dev0_pairs.json 的 by_order。",
        "",
        "## START 首批反馈",
        "",
        "16 组各抽 8 次，对同一批 128 条回答离线套用两种掩码。"
        "混奖指同组同时有 0 和 1，正关联指奖励更集中在绑定命中的回答。",
        "",
    ]
    for arm in ("ONE", "BI"):
        row = diag["groups"][arm]
        lines.append(
            f"- {arm} 开放 {row['open']}/16 组，其中 {row['active']} 组混奖，"
            f"{row['active_positive']} 组呈正关联。"
        )
    n = sum(r["n"] for r in diag["h_replay"].values())
    lines += [
        "",
        f"H 题中有 {n} 条报告授权回答完成三种复评，J_train、J_eval 和严格绑定命中均无分歧。"
        "同值报告无法区分来源。每个报告角色仅有 3 个 D3 组，缺少成对输出时无法估计差异。",
        "",
        "本次未更新参数，无法估计完整梯度步耗时，也无法据此判断 ONE 与 BI 的训练效果。"
        "逐角色计数见 diagnostics.json。failure_examples.json 依次检查绑定、数值、证书或结束状态，"
        "每类只列首个可用例子。",
        "",
        "## 下一步",
        "",
    ]
    m = dev["M50"]
    if diag["review_required"]:
        lines.append(
            "优先核对以下角色的无效或截断回答，并逐题对照双源模板，保留全部题目。"
            + "、".join(diag["review_required"])
        )
    elif m["Q3"] >= 26 / 32 and min(m[f"p{a}"] for a in "CRT") >= 28 / 32:
        lines.append(
            "M50 达到预设冻结评测参考线。可优先在独立正式面板评测 START 与 M50。"
            "如需检验反馈分配的因果效果，仍需训练 ONE 和 BI。"
        )
    else:
        lines.append(
            "M50 未达到预设冻结评测参考线。技术核查通过后，建议将 ONE 和 BI 各训练至第 4 步，"
            "检查实际混奖、更新和耗时，再决定后续预算。"
        )
    return "\n".join(lines) + "\n"


def report(kit: Path, out: Path):
    """Rebuild derived files only after all four kit readers and shadow checks pass."""
    kit, out = kit.resolve(strict=True), out.resolve(strict=True)
    with tempfile.TemporaryDirectory(dir=out) as folder:
        tmp = Path(folder)
        _official(kit, out, tmp)
        diag = _diagnostics(kit, out, tmp)
        dev = json.loads((tmp / "dev0.json").read_text())["DEV"]
        (tmp / SUMMARY).write_text(_summary(dev, diag), encoding="utf-8")
        for file in tmp.iterdir():
            file.replace(out / file.name)
    return diag


def pack(kit: Path, out: Path) -> Path:
    """Package only direct diagnostic files and experiment sources, never nested trajectories."""
    target = out / "B3_V2_PILOT_RETURN.zip"
    sources = Path(__file__).resolve().parent
    members = {
        p.name: p
        for p in out.iterdir()
        if p.suffix in {".json", ".jsonl", ".md", ".log"} and p.is_file() and not p.is_symlink()
    }
    members.update(
        {
            f"sr_rule_multisource/{p.name}": p
            for p in sources.iterdir()
            if p.suffix in {".py", ".sh", ".md"} and p.is_file() and not p.is_symlink()
        }
    )
    members["kit/SHA256SUMS"] = kit / "SHA256SUMS"
    if SUMMARY not in members:
        raise ValueError("Pilot summary missing")
    manifest = []
    with tempfile.TemporaryDirectory(dir=out) as folder:
        path = Path(folder) / target.name
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name, file in sorted(members.items()):
                content = file.read_bytes()
                archive.writestr(name, content)
                manifest.append(f"{hashlib.sha256(content).hexdigest()}  {name}\n")
            archive.writestr("SHA256SUMS", "".join(manifest))
        with zipfile.ZipFile(path) as archive:
            if archive.testzip() is not None:
                raise ValueError("Invalid pilot archive")
        path.replace(target)
    return target
