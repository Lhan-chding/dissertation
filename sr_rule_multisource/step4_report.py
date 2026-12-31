"""Offline, paired ONE/BI checks for the fixed four-step DEV checkpoint."""

# ruff: noqa: RUF001  -- Chinese punctuation in the experiment report.
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from .report import BITS, _rows, _write

ARMS = ("ONE", "BI")
ROLE = "CRT"
SOURCES = ("C", "R", "T", "MIXED", "OTHER", "INVALID")
METRICS = {
    "C": "pC",
    "R": "pR",
    "T": "pT",
    "CR": "Q_CR",
    "RT": "Q_RT",
    "Q3": "Q3",
    "SBA": "Q3_SBA",
    "J": "Q3_J",
}


def _official(kit, out, tmp):
    dev = ("--scores", out / "dev4.jsonl", "--arms", *ARMS)
    train = ("--records", out / "train_scores.jsonl", "--steps", "4", "--arms", *ARMS)
    jobs = {
        "dev4": ("pilot", *dev),
        "dev4_pairs": ("pair_readout", "--panel", "data/dev.jsonl", "--draws", "1", *dev),
        "train_stats": ("signals", *train),
        "train_edges": ("edges", *train),
    }
    for name, (script, *args) in jobs.items():
        subprocess.run(
            [sys.executable, "-B", f"{script}.py", *args, "--out", tmp / f"{name}.json"],
            cwd=kit,
            check=True,
        )


def _checked(kit, out, *, train):
    panel, scores = ("train", "train_scores") if train else ("dev", "dev4")
    refs = {r["key"]: r for r in _rows(kit / "data" / f"{panel}.jsonl")}
    fields = ("root_id", "variant", "authority", "order")
    if train:
        fields += ("step", "slot")
    for r in _rows(out / f"{scores}.jsonl"):
        ref = refs[r["key"]]
        if any(r[k] != ref[k] for k in fields):
            raise ValueError(f"Score metadata changed at {r['key']}")
        if any(type(r[k]) is not int or r[k] not in (0, 1) for k in (*BITS, "c_strict")):
            raise ValueError("Invalid scoring bit")
        if r["c_strict"] != r["target"] or r["truncated"] not in (0, 1):
            raise ValueError("Invalid target or truncation")
        if train and r["mode"] != "on_policy":
            raise ValueError("Expected on-policy training records")
        if not train and "seed" in r and str(r["seed"]) != ref["seeds"][0]:
            raise ValueError("Wrong DEV draw")
        yield r


def _train(rows, stats, edges):
    grouped = defaultdict(list)
    replay = defaultdict(Counter)
    for r in rows:
        arm, role = r["arm"], r["authority"]
        grouped[arm, r["key"]].append(r)
        if r["variant"] == "H" and role != "C":
            for case in ("original", "swapped", "d3"):
                score = r.get("h_replay", {}).get(case, {})
                if any(score.get(k) != r[k] for k in ("J_train", "J_eval", "c_strict")):
                    raise ValueError(f"H replay missing or disagrees for {r['key']}")
            replay[arm][role] += 1
    for (_, key), group in grouped.items():
        j = sum(r["J_train"] for r in group)
        t = sum(r["target"] for r in group)
        f = 8 * sum(r["target"] * r["J_train"] for r in group) - t * j
        if len(group) != 8 or any(r["F"] != f for r in group):
            raise ValueError(f"Invalid F at {key}")

    # signals.py has already verified the two masks, G8 draws, seeds and advantages.
    result = {}
    for arm in ARMS:
        windows = {}
        for window in ("step01", "step02", "step03", "step04", "all"):
            total = Counter()
            d3 = {}
            for variant in ("D3", "H"):
                for role in ROLE:
                    counts = stats[f"{arm}/{window}/{variant}/{role}"]
                    total.update(counts)
                    if variant == "D3":
                        d3[role] = counts
            steps = 4 if window == "all" else 1
            if total["groups"] != 16 * steps or total["policy_groups"] != 9 * steps:
                raise ValueError(f"Unexpected mask budget for {arm}/{window}")
            windows[window] = dict(total=total, D3=d3)
        directions = {
            edge: edges[f"{arm}/all/{edge}"]["open_separable"]
            for edge in ("C->R", "C->T", "R->C", "T->C", "R->T", "T->R")
        }
        if list(directions.values()) != [12] * 4 + ([12, 0] if arm == "ONE" else [6, 6]):
            raise ValueError(f"Unexpected four-step opportunities for {arm}")
        result[arm] = dict(windows=windows, h_replay=replay[arm], open_separable=directions)
    return result


def _success(root, event):
    if event == "SBA":
        return all(r["S"] and r["B"] and r["A"] for r in root.values())
    if event == "J":
        return all(r["J_eval"] for r in root.values())
    return all(root[role]["target"] for role in (ROLE if event == "Q3" else event))


def _dev(rows, official):
    data = {arm: defaultdict(dict) for arm in ARMS}
    for r in rows:
        data[r["arm"]][r["root_id"]][r["authority"]] = r
    summary, paired, flags = {}, {}, []
    for arm, roots in data.items():
        roles = {}
        for role in ROLE:
            items = [g[role] for g in roots.values()]
            sources = Counter(r["source"] for r in items)
            counts = {k: sum(r[k] for r in items) for k in (*BITS, "truncated")}
            if counts["json_valid"] < 24 or counts["truncated"] >= 4:
                flags.append(f"{arm}/{role}")
            roles[role] = dict(
                counts=counts,
                sources={s: sources[s] for s in SOURCES},
                SBA=sum(r["S"] * r["B"] * r["A"] for r in items),
            )
        summary[arm] = roles
    for event, metric in METRICS.items():
        passed = {}
        for arm, roots in data.items():
            passed[arm] = {key for key, g in roots.items() if _success(g, event)}
            if len(passed[arm]) != 32 * official[arm][metric]:
                raise ValueError(f"DEV metric mismatch at {arm}/{event}")
        one, bi = passed["ONE"], passed["BI"]
        paired[event] = dict(
            ONE=len(one),
            BI=len(bi),
            both=len(one & bi),
            gain=len(bi - one),
            loss=len(one - bi),
            delta_pp=(len(bi) - len(one)) * 100 / 32,
        )
    return dict(n=32, roles=summary, paired=paired, review_required=flags)


def _summary(train, dev):
    lines = [
        "# 三来源反馈第 4 步检查",
        "",
        "DEV 共 32 道底题，每题分别指定图表 C、报告 R 和报告 T，各采样一次。"
        "CR、RT 要求相应两次绑定均正确，Q₃ 要求三次均正确。"
        "SBA 要求三次选择、绑定和计算均正确，J 要求三次均获得完整评测奖励。",
        "",
        "| 同题指标 | ONE | BI | 仅 BI 命中 | 仅 ONE 命中 | BI 减 ONE（百分点） |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, r in dev["paired"].items():
        lines.append(
            f"| {name} | {r['ONE']}/32 | {r['BI']}/32 | {r['gain']} | {r['loss']} "
            f"| {r['delta_pp']:+.2f} |"
        )
    lines += [
        "",
        "各授权的完整绑定命中、混合、其他和无效回答均按 32 条计。"
        "J 使用完整证书评分，SBA 使用三个字段是否同时正确。",
        "",
        "| 组别 | 授权 | 选 C | 选 R | 选 T | 混合 | 其他 | 无效 | JSON 有效 | 截断 | SBA | J |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        for role, r in dev["roles"][arm].items():
            counts = r["counts"]
            nums = [
                *r["sources"].values(),
                counts["json_valid"],
                counts["truncated"],
                r["SBA"],
                counts["J_eval"],
            ]
            lines.append(f"| {arm} | {role} | " + " | ".join(map(str, nums)) + " |")
    if dev["review_required"]:
        lines += [
            "",
            "以下授权需核查 JSON 或截断原因，保留全部样本。" + "、".join(dev["review_required"]),
        ]
    lines += [
        "",
        "## 训练信号",
        "",
        "每步 16 组，每组 8 条，9 组开放策略反馈。混奖指组内同时有 0 和 1。"
        "正关联指奖励更集中在目标绑定命中的回答。D3 每步每种授权 24 条，"
        "最后三列分别给出绑定命中数和训练奖励为 1 的条数。",
        "",
        "| 组别 | 步 | 混奖 | 开放混奖 | 开放且正关联 | "
        "C 命中 / 奖励 | R 命中 / 奖励 | T 命中 / 奖励 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        for step, r in train[arm]["windows"].items():
            total = r["total"]
            label = "合计" if step == "all" else int(step[-2:])
            d3 = " | ".join(f"{c['hits']} / {c['J']}" for c in r["D3"].values())
            lines.append(
                f"| {arm} | {label} | {total['mixed']} | {total['active']} | "
                f"{total['active_positive']} | {d3} |"
            )
    lines.append("")
    for arm in ARMS:
        replay = train[arm]["h_replay"]
        lines.append(
            f"- {arm} 的 H 报告授权复评中，R 有 {replay['R']} 条，T 有 {replay['T']} 条，均无分歧。"
        )
    lines += [
        "",
        "H 中两份报告同值，无法据此分辨两份报告。逐步各授权的信号见 train_stats.json，"
        "有向对照见 train_edges.json，按报告顺序分层的 DEV 矩阵见 dev4_pairs.json。",
        "",
        "本次只检查单一种子下的训练信号与 DEV，未做正式评测。后续步数由预算和技术状态决定。",
    ]
    return "\n".join(lines) + "\n"


def report(kit: Path, out: Path):
    """Run kit readers and publish only after validating all groups and paired counts."""
    kit, out = kit.resolve(strict=True), out.resolve(strict=True)
    with tempfile.TemporaryDirectory(dir=out) as folder:
        tmp = Path(folder)
        _official(kit, out, tmp)
        stats = json.loads((tmp / "train_stats.json").read_text())
        edges = json.loads((tmp / "train_edges.json").read_text())["edges"]
        official = json.loads((tmp / "dev4.json").read_text())["DEV"]
        train = _train(_checked(kit, out, train=True), stats, edges)
        dev = _dev(_checked(kit, out, train=False), official)
        result = dict(train=train, dev=dev)
        _write(tmp / "step4_summary.json", result)
        (tmp / "STEP4_zh.md").write_text(_summary(train, dev), encoding="utf-8")
        for path in tmp.iterdir():
            path.replace(out / path.name)
    return result
