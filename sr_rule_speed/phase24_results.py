"""Report paired authority-switching effects on the six held-out A_TIES policies."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from sr_rule_mechanism.runtime.evaluation import read_rows
from sr_rule_mechanism.runtime.evaluation_panels import sha
from sr_rule_mechanism.runtime.probe_analysis import interval_weights
from sr_rule_speed.phase16_results import paired_counts
from sr_rule_speed.phase8_results import ARMS, PARENTS


def verified_requests(run):
    from sr_rule_speed.phase24_eval import shard_requests

    design = run / "evaluation/freeze"
    manifest = json.loads((design / "FREEZE.json").read_bytes())
    if manifest != json.loads((run / "DESIGN_FREEZE.json").read_bytes())["evaluation_manifest"]:
        raise ValueError("Evaluation freeze differs from the registered campaign")
    for name in ("cases.jsonl", "requests.jsonl"):
        if sha(design / name) != manifest["files"][name]:
            raise ValueError(f"Changed evaluation input: {name}")
    shards = [shard_requests(design, i) for i in range(8)]
    all_requests = [r for shard in shards for r in shard.values()]
    main = {r["root_id"]: r["stratum"] for r in all_requests}
    if (len(all_requests) != 2048 or len({r["request_key"] for r in all_requests}) != 2048
            or len(main) != 256 or sorted(Counter(main.values()).values()) != [64] * 4):
        raise ValueError("Incomplete AUTH_MAIN requests or strata")
    dev = {r["root_id"] for r in read_rows(design / "requests.jsonl")
           if r["task"] == "A_TIES" and r["panel"] == "DEV"}
    keys = defaultdict(set)
    for row in read_rows(design / "cases.jsonl"):
        if row["root_id"] in main or row["root_id"] in dev:
            keys[row["root_id"]].update(row["keys"])
    if (len(dev) != 32 or set(main) & dev or any(not keys[r] for r in set(main) | dev)
            or set.union(*(keys[r] for r in main)) & set.union(*(keys[r] for r in dev))):
        raise ValueError("Held-out main worlds overlap DEV or are missing")
    return shards, sorted((st, rid) for rid, st in main.items())


def endpoint_scores(run, parent, arm, shards, ordered, design_sha):
    from sr_rule_speed.phase24_eval import shard_folder

    path = run / "paths/A_TIES" / parent / "r1" / arm / "step-024/COMMIT.json"
    marker = json.loads(path.read_bytes())
    identity = dict(task="A_TIES", parent=parent, arm=arm, replicate=1, step=24,
                    state_binding=marker["state_sha256"], design_sha256=design_sha)
    if marker["step"] != 24 or any(marker["identity"][k] != identity[k]
                                   for k in ("task", "parent", "arm", "replicate")):
        raise ValueError(f"Wrong checkpoint at {path}")
    roots = defaultdict(dict)
    for shard, allowed in enumerate(shards):
        folder = shard_folder(run, parent, arm, shard)
        receipt = json.loads((folder / "RECEIPT.json").read_bytes())
        if (receipt["endpoint"] != identity or receipt["count"] != 256 or receipt["panel"] != "AUTH_MAIN"
                or receipt["shard"] != shard or len(allowed) != 256):
            raise ValueError(f"Invalid scoped receipt at {folder}")
        seen = set()
        for name, digest in receipt["attempts"].items():
            if Path(name).name != name or not name.startswith("attempt-") or not name.endswith(".jsonl"):
                raise ValueError(f"Unexpected attempt name at {folder}")
            checksum = hashlib.sha256()
            with (folder / name).open("rb") as stream:
                for line in stream:
                    checksum.update(line)
                    if not line.endswith(b"\n"):
                        continue
                    row = json.loads(line)
                    req = row["request"]
                    key = req["request_key"]
                    slot = req["view"], req["draw"]
                    entries = roots[req["root_id"]]
                    generation_id = f"EVAL/A_TIES/{parent}/r1/{arm}/24/{key}"
                    if (key in seen or allowed.get(key) != req or slot in entries
                            or req["panel"] != "AUTH_MAIN" or req["task"] != "A_TIES"
                            or row["endpoint"] != identity or row["raw"]["policy_sha256"] != marker["policy_sha256"]
                            or row["raw"]["request_id"] != generation_id or row["raw"]["seed"] != req["seed"]):
                        raise ValueError(f"Conflicting held-out answer {key} at {folder}")
                    entries[slot] = int(row["score"]["c_strict"] == 1)
                    seen.add(key)
            if checksum.hexdigest() != digest:
                raise ValueError(f"Changed held-out attempt at {folder / name}")
        if seen != set(allowed):
            raise ValueError(f"Incomplete held-out shard at {folder}")
    return root_metrics(roots, ordered)


def root_metrics(roots, ordered):
    scores = []
    expected_slots = {(view, draw) for view in ("chart", "list") for draw in range(4)}
    for _, rid in ordered:
        values = roots[rid]
        if set(values) != expected_slots:
            raise ValueError(f"Incomplete draw or authority pairing at {rid}")
        chart = sum(values["chart", d] for d in range(4)) / 4
        alternate = sum(values["list", d] for d in range(4)) / 4
        paired = sum(values["chart", d] * values["list", d] for d in range(4)) / 4
        scores.append((chart, alternate, chart * alternate, paired))
    return np.array(scores)


def write_report(run: Path) -> Path:
    run = Path(run)
    shards, ordered = verified_requests(run)
    design_sha = sha(run / "evaluation/freeze/FREEZE.json")
    results = {(p, a): endpoint_scores(run, p, a, shards, ordered, design_sha) for p in PARENTS for a in ARMS}
    dev = paired_counts(run)
    weights = interval_weights([st for st, _ in ordered])
    lines = [
        "# 任务 A 第 24 步独立主评测", "",
        "六条路径各在同一批 256 道独立主评测题上作答。每题按图表、按列表各独立采样四次，共 12,288 个回答。"
        "评分沿用第 16 步的严格选集正确性，无法判定计错。", "",
        "主指标 Q_ind 先逐题计算两种授权正确率的乘积，再对题目取平均。"
        "同序双对率 Q_pair 对同题同抽样序号的两次回答计分，与第 16 步的逐对计数口径一致。", "",
        "| 起点 | 训练组 | 图表选对 /1024 | 列表选对 /1024 | Q_ind | 同序双对 /1024 | Q_pair |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (parent, arm), data in results.items():
        chart, alternate, independent, paired = data.mean(axis=0)
        lines.append(f"| {parent} | {arm} | {round(chart*1024)} | {round(alternate*1024)} | "
                     f"{independent:.2%} | {round(paired*1024)} | {paired:.2%} |")
    lines.extend(["", "下表按起点比较 M50 对两个对照组的优势。差值与括号内的 95% 区间均以百分点计。", "",
                  "| 起点 | 比较 | 第 16 步 DEV 同题双对差值 | 第 24 步 MAIN Q_ind 差值 | 第 24 步 MAIN Q_pair 差值 |",
                  "|---|---|---:|---:|---:|"])
    verdicts = []
    for parent in PARENTS:
        for control in ("C100", "MZERO_L"):
            old = (dev[parent, "M50", 16]["both_draws"] - dev[parent, control, 16]["both_draws"]) / 32
            differences = results[parent, "M50"][:, 2:] - results[parent, control][:, 2:]
            means = differences.mean(axis=0) * 100
            intervals = np.quantile(weights @ differences, [.025, .975], axis=0).T * 100
            cells = [f"{v:+.2f}（{lo:+.2f}, {hi:+.2f}）" for v, (lo, hi) in zip(means, intervals)]
            lines.append(f"| {parent} | M50 − {control} | {old*100:+.2f} | " + " | ".join(cells) + " |")
            if control == "C100":
                if old > 0 and all(means > 0):
                    verdicts.append(f"{parent} 在两个主评测读数上均保持第 16 步的正向优势。")
                elif all(means <= 0):
                    verdicts.append(f"{parent} 在两个主评测读数上均未表现出 M50 高于 C100 的优势。")
                else:
                    verdicts.append(f"{parent} 的方向见表，主指标与同序双对指标需分别判读。")
    lines.extend(["", "".join(verdicts), "", "第 16 步用开发集，第 24 步用独立主评测集，跨阶段比较只描述方向。"
                  "两个训练起点各用一个固定训练种子。95% 区间在四种题型内配对重采样题目 10,000 次，"
                  "每次保留各训练组、两种授权和全部抽样的对应关系。区间只反映这些已训练模型的题目抽样不确定性。", ""])
    target = run / "analysis/PHASE24_AUTH_MAIN_zh.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=target.parent, delete=False) as stream:
        stream.write("\n".join(lines))
    os.replace(stream.name, target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    print(write_report(parser.parse_args().run))
