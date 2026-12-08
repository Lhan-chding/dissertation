"""Render the six preselected A_TIES step-8 DEV endpoints once complete."""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

from sr_rule_mechanism.runtime.analysis import summarize_endpoint
from sr_rule_mechanism.runtime.evaluation_panels import sha


PARENTS = ("b0", "b1")
ARMS = ("C100", "M50", "MZERO_L")
METRICS = ("chart", "alternate", "both_draws")


def write_report(run: Path) -> Path:
    run = Path(run)
    design = run / "evaluation/freeze"
    design_sha = sha(design / "FREEZE.json")
    endpoints = {}
    common_roots = None
    for parent in PARENTS:
        for arm in ARMS:
            folder = run / "evaluation/A_TIES" / parent / "r1" / arm / "08"
            receipt = json.loads((folder / "RECEIPT.json").read_text())
            checkpoint = run / "paths/A_TIES" / parent / "r1" / arm / "step-008/COMMIT.json"
            expected = dict(task="A_TIES", parent=parent, replicate=1, arm=arm, step=8,
                            state_binding=json.loads(checkpoint.read_text())["state_sha256"],
                            design_sha256=design_sha)
            if receipt["endpoint"] != expected or receipt["count"] != 64:
                raise ValueError(f"Unexpected step-8 DEV endpoint at {folder}")
            _, roots, _ = summarize_endpoint(folder, design)
            root_ids = {row["root_id"] for row in roots}
            if (len(roots) != 32 or len(root_ids) != 32 or
                    any(row["panel"] != "DEV" or row["draws"] != 1 for row in roots) or
                    (common_roots is not None and root_ids != common_roots)):
                raise ValueError(f"Unpaired or incomplete DEV roots at {folder}")
            common_roots = root_ids
            endpoints[parent, arm] = {key: int(sum(row[key] for row in roots)) for key in METRICS}

    lines = [
        "# 任务 A 第 8 步开发集结果", "",
        "两个训练起点各用首个预设种子 2026120711。六组评测使用相同的 32 道题，"
        "每题按图表、按列表各独立采样一次，共 384 个回答。"
        "正确指选中了授权来源要求的类别集合，无法判定的回答按错误计。", "",
        "| 起点 | 训练组 | 按图表选对 | 按列表选对 | 同题两次都选对 |",
        "|---|---|---:|---:|---:|",
    ]
    for (parent, arm), values in endpoints.items():
        cells = " | ".join(f"{values[k]}/32" for k in METRICS)
        lines.append(f"| {parent} | {arm} | {cells} |")
    lines.extend(["", "同题配对差值以百分点表示。每净增加一道题约为 3.13 个百分点。", "",
                  "| 起点 | 比较 | 图表差值 | 列表差值 | 同题双对差值 |",
                  "|---|---|---:|---:|---:|"])
    for parent in PARENTS:
        for control in ("C100", "MZERO_L"):
            left, right = endpoints[parent, "M50"], endpoints[parent, control]
            cells = " | ".join(f"{(left[k] - right[k]) * 100 / 32:+.2f}" for k in METRICS)
            lines.append(f"| {parent} | M50 − {control} | {cells} |")
    lines.extend(["", "M50 对 C100 比较双授权训练与全图表授权训练。M50 对 MZERO_L 比较"
                  "在相同训练题上保留或置零列表组策略优势的差异。"
                  "每个起点只有一次训练重复，结果用于判断是否值得延长训练。", ""])
    target = run / "analysis/PHASE8_DEV_zh.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, encoding="utf-8", delete=False) as temp:
        temp.write("\n".join(lines))
    os.replace(temp.name, target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    print(write_report(parser.parse_args().run))
