"""Compare the same six A_TIES DEV endpoints at updates eight and sixteen."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from sr_rule_mechanism.runtime.analysis import summarize_endpoint
from sr_rule_mechanism.runtime.evaluation_panels import sha
from sr_rule_speed.phase8_results import ARMS, METRICS, PARENTS


def paired_counts(run: Path):
    design = run / "evaluation/freeze"
    design_sha = sha(design / "FREEZE.json")
    common_roots = None
    counts = {}
    for parent in PARENTS:
        for arm in ARMS:
            path = Path("A_TIES") / parent / "r1" / arm
            for step in (8, 16):
                folder = run / "evaluation" / path / f"{step:02d}"
                receipt = json.loads((folder / "RECEIPT.json").read_bytes())
                checkpoint = run / "paths" / path / f"step-{step:03d}" / "COMMIT.json"
                expected = dict(task="A_TIES", parent=parent, replicate=1, arm=arm, step=step,
                                state_binding=json.loads(checkpoint.read_bytes())["state_sha256"],
                                design_sha256=design_sha)
                if receipt["endpoint"] != expected or receipt["count"] != 64:
                    raise ValueError(f"Invalid DEV checkpoint binding or count at {folder}")
                _, roots, _ = summarize_endpoint(folder, design)
                ids = {row["root_id"] for row in roots}
                if (len(roots) != 32 or len(ids) != 32
                        or any(row["panel"] != "DEV" or row["draws"] != 1 for row in roots)
                        or (common_roots is not None and ids != common_roots)):
                    raise ValueError(f"Unpaired DEV roots at {folder}")
                common_roots = ids
                counts[parent, arm, step] = {key: int(sum(row[key] for row in roots)) for key in METRICS}
    return counts


def write_report(run: Path) -> Path:
    run = Path(run)
    counts = paired_counts(run)
    lines = [
        "# 任务 A 第 16 步开发集结果", "",
        "六条路径从各自的第 8 步检查点续训。每个起点使用种子 2026120711。两个检查点均评测同一批 32 道题，"
        "每题按图表和列表各作答一次，每个检查点共 384 个回答。选中授权来源要求的类别集合计为正确，无法判定计错。", "",
        "每格给出第 8 步 → 第 16 步的正确题数，分母均为 32。双对指同一道题在切换授权后，两次都选对。", "",
        "| 起点 | 训练组 | 按图表选对 | 按列表选对 | 同题双对 |",
        "|---|---|---:|---:|---:|",
    ]
    for parent in PARENTS:
        for arm in ARMS:
            before, after = (counts[parent, arm, step] for step in (8, 16))
            cells = " | ".join(f"{before[k]} → {after[k]}" for k in METRICS)
            lines.append(f"| {parent} | {arm} | {cells} |")
    lines.extend(["", "每格给出第 8 步 → 第 16 步的组间差值，单位为百分点。正数表示 M50 较高。", "",
                  "| 起点 | 比较 | 图表差值 | 列表差值 | 同题双对差值 |",
                  "|---|---|---:|---:|---:|"])
    for parent in PARENTS:
        for control in ("C100", "MZERO_L"):
            cells = []
            for key in METRICS:
                deltas = [counts[parent, "M50", step][key] - counts[parent, control, step][key]
                          for step in (8, 16)]
                cells.append(" → ".join(f"{value * 100 / 32:+.2f}" for value in deltas))
            lines.append(f"| {parent} | M50 − {control} | " + " | ".join(cells) + " |")
    lines.extend(["", "M50 与 C100 比较双授权训练和全图表授权训练。M50 与 MZERO_L 使用相同的授权日程，"
                  "后者将列表组的策略优势置零。每个起点只有一次训练重复。", ""])
    target = run / "analysis/PHASE16_DEV_zh.md"
    target.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=target.parent, encoding="utf-8", delete=False) as temp:
        temp.write("\n".join(lines))
    os.replace(temp.name, target)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    print(write_report(parser.parse_args().run))
