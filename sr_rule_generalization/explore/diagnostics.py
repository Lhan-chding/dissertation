"""Post-hoc matched root and intervention checks. Read-only with respect to runs."""

import csv
from pathlib import Path
from statistics import mean

from sr_rule_generalization.explore.verify import ARMS, ROOT, SCALES, bank, choose
from sr_rule_generalization.v4.paired import load, need, rows, table


def margins(readings, index):
    need(len(readings) == 64, "probe coverage")
    result = []
    for a, b in zip(readings[::2], readings[1::2], strict=True):
        u = (a[index] + b[index]) / 2
        g = a[index] - b[index]
        result.append((u, g))
    return result


def crossings(bias, separation):
    # Recombination is algebra only. A synthetic count is not free generation.
    return sum(g > 2 * abs(u) for (u, _), (_, g) in zip(bias, separation, strict=True))


def analyze(source, destination):
    gates = {k: bank(k)[2] for k in SCALES}
    need(gates == load(ROOT / "gates.json") and choose(gates) == "V40", "selection")
    with (source / "dev.csv").open() as f:
        results = list(csv.DictReader(f))
    with (source / "steps.csv").open() as f:
        steps = list(csv.DictReader(f))
    v = {a: load(ROOT / a / "done.json")["probe"] for a in ARMS}
    v["START"] = load(ROOT / "validated0.json")["start"]
    records = {a: [x for x in results if x["arm"] == a] for a in v}
    for d in records.values():
        need([r["key"] for r in d] == [f"B.DEV.{i:04}" for i in range(64)], "panel order")
    for n in range(1, 9):
        m, p = [load(ROOT / a / f"{n:02}.json") for a in ("MX", "PX")]
        need(
            m["policy"] == p["policy"]
            and m["optimizer"] == p["optimizer"]
            and not p["diagnostics"]["triggered"],
            "single identity",
        )
    need(
        [r["r"]["tokens"] for r in rows(ROOT / "MX/eval.jsonl")]
        == [r["r"]["tokens"] for r in rows(ROOT / "PX/eval.jsonl")],
        "single answers",
    )
    checks = []
    for arm in ARMS:
        group = [s for s in steps if s["arm"] == arm]
        need(len(group) == 8, "updates")
        checks.append(
            dict(
                arm=arm,
                negative=sum(float(r["cosine"] or "0") < 0 for r in group),
                interventions=sum(r["triggered"] == "True" for r in group),
                bias_increases=sum(float(r["bias"]) > 0 for r in group),
                mean_bias_change=mean(float(r["bias"]) for r in group),
                C_loss_increases=sum(float(r["C"]) > 0 for r in group),
                X_loss_increases=sum(float(r["X"]) > 0 for r in group),
            )
        )
    changes = []
    math_rows = []
    for before, after in (("MD", "PD"), ("PD", "PX"), ("MD", "MX")):
        for i, (a, b) in enumerate(zip(records[before], records[after], strict=True)):
            if a["source"] != b["source"]:
                changes.append(
                    dict(
                        before=before,
                        after=after,
                        key=a["key"],
                        side=a["side"],
                        source_before=a["source"],
                        source_after=b["source"],
                        calc_before=a["calc"],
                        calc_after=b["calc"],
                        old_values=a["operands"],
                        new_values=b["operands"],
                        first_before=v[before][i][0],
                        first_after=v[after][i][0],
                        digits_before=v[before][i][1],
                        digits_after=v[after][i][1],
                    )
                )
        for i, metric in enumerate(("first", "digits")):
            x, y = [margins(v[a], i) for a in (before, after)]
            math_rows.append(
                dict(
                    before=before,
                    after=after,
                    metric=metric,
                    baseline=crossings(x, x),
                    swap_bias=crossings(y, x),
                    swap_gap=crossings(x, y),
                    final=crossings(y, y),
                )
            )
    destination.mkdir(exist_ok=False)
    for name, items in (
        ("directions", checks),
        ("source_changes", changes),
        ("algebra", math_rows),
    ):
        table(destination / (name + ".csv"), items)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    analyze(args.source, args.destination)
