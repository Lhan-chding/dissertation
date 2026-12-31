"""Aggregates only. Keep raw texts, keys, cells and individual ratings on site."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from sr_rule_mechanism.runtime.training import load_json, read_rows, require

from . import dev96
from .step4_g8 import OUT


def order_counts(scores):
    """Separate sensitivity to report position from consistently choosing its identity."""
    table = {(r["arm"], r["root_id"], r["condition"], r["authority"]): r for r in scores}
    roots = {r["root_id"] for r in scores}
    require(len(table) == len(scores) == 512 and len(roots) == 32, "Incomplete crossed set")
    summary = {}
    for arm in ("START", "M50"):
        branch = {}
        for role in "CRT":
            pairs = Counter(
                (table[arm, r, "RT", role]["source"], table[arm, r, "TR", role]["source"])
                for r in roots
            )
            branch[role] = dict(
                same_C=pairs["C", "C"],
                same_R=pairs["R", "R"],
                same_T=pairs["T", "T"],
                first=pairs["R", "T"],
                last=pairs["T", "R"],
                transitions={a + "-" + b: n for (a, b), n in pairs.items()},
            )
        for cond in ("RT", "TR"):
            branch[cond] = dict(
                CRT_patterns=Counter(
                    " ".join(table[arm, r, cond, a]["source"] for a in "CRT") for r in roots
                )
            )
        summary[arm] = branch
    return summary


def g8_overview(paired, evidence):
    result = {}
    for arm, roots in paired["per_input"].items():
        counts = paired["panels"]["all"]["counts"][arm]
        require(len(roots) == 32 and evidence["by_arm"][arm]["n"] == 256, "Incomplete policy")
        result[arm] = dict(
            by_order={k: p["counts"][arm] for k, p in paired["panels"].items()},
            audit=evidence["by_arm"][arm],
            no_report_contrast=counts["F_positive"] - counts["C_over_either"],
        )
    changes = {}
    for name, metrics in evidence["transitions"].items():
        changes[name] = {k: {j: len(v) for j, v in t.items()} for k, t in metrics.items()}
    return dict(arms=result, changes=changes, deltas=paired["panels"]["all"]["changes"])


def overlap(scores):
    """Track reused outcomes, without treating draw numbers as independent seeds."""
    index = {(s["arm"], s["root_id"], s["draw"]): s for s in scores}
    require(len(index) == len(scores) == 768, "Missing or duplicate G8 draw")
    result = {}
    for arm in ("ONE_4", "BI_4"):
        draws = [s for s in scores if s["arm"] == arm]
        require(len(draws) == 256, "Missing arm")
        result[arm] = {}
        for metric in ("target", "C_complete", "C_present"):
            pairs = [(s, index["START", s["root_id"], s["draw"]]) for s in draws if s[metric]]
            result[arm][metric] = dict(
                hits=len(pairs),
                both=sum(b[metric] for _, b in pairs),
                identical=sum(a["full_text"] == b["full_text"] for a, b in pairs),
            )
    return result


def main():
    if (OUT / "evidence.json").exists():
        dev96.stable(OUT / "overlap.json", overlap(read_rows(OUT / "scores768.jsonl")))
        dev96.stable(
            OUT / "overview.json",
            g8_overview(load_json(OUT / "paired.json"), load_json(OUT / "evidence.json")),
        )
    if Path("retained/scores.jsonl").exists():
        dev96.stable(
            Path("retained/orders.json"), order_counts(read_rows(Path("retained/scores.jsonl")))
        )


if __name__ == "__main__":
    main()
