"""Post-hoc view overlap and original-prompt choice, with no additional updates."""

import csv
from pathlib import Path

from sr_rule_generalization.online.readout import (
    ARMS,
    GEMMA,
    HISTORY,
    ROOT,
    keyed,
    load,
    need,
    rows,
    table,
)


def overlap(side, j, c, sources):
    need(len(j) == len(c) == len(sources) == 8, "G8")
    wins = {i % 2 for i in range(8) if j[i] == c[i] == 1 and sources[i] == side}
    losses = {
        i % 2 for i in range(8) if not j[i] and sources[i] in ("C", "X") and sources[i] != side
    }
    direct = bool(
        wins and losses and 8 * sum(a * b for a, b in zip(j, c, strict=True)) > sum(j) * sum(c)
    )
    return dict(
        direct=int(direct),
        within_original=int(direct and 0 in wins & losses),
        within_moved=int(direct and 1 in wins & losses),
        cross_only=int(direct and not (wins & losses)),
        win_original=int(direct and 0 in wins),
        win_moved=int(direct and 1 in wins),
    )


def records(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def main(out):
    counts = []
    probe = []
    for arm in ARMS:
        for n in (0, 4, 8):
            v = load(ROOT / arm / ("start.json" if n == 0 else f"probe{n}.json"))["probe"]
            for i, m in enumerate(("first", "digits")):
                probe.append(
                    dict(
                        arm=arm,
                        n=n,
                        metric=m,
                        chart=sum(r[i] > 0 for r in v[::2]),
                        report=sum(r[i] < 0 for r in v[1::2]),
                        both=sum(a[i] > 0 > b[i] for a, b in zip(v[::2], v[1::2], strict=True)),
                    )
                )
        answers = keyed(rows(ROOT / arm / "train.jsonl"), 1024)
        for n in range(1, 9):
            for g in rows(ROOT / arm / f"steps/{n:02}/groups.jsonl"):
                if g["variant"] != "D":
                    continue
                k = g["input_key"]
                s = [answers[k, i]["s"]["source"] for i in range(8)]
                counts.append(
                    dict(
                        arm=arm,
                        step=n,
                        key=k,
                        side=g["side"],
                        **overlap(g["side"], g["J"], g["c"], s),
                    )
                )
    need(len(counts) == 192, "D coverage")
    q = records(HISTORY.parent / "qwen/groups.csv")
    dev = records(HISTORY.parent / "qwen/dev.csv")
    comparison = []
    for p in ("b0", "b1"):
        cases = [
            r
            for r in q
            if r["parent"] == p
            and r["arm"] == "M50"
            and int(r["step"]) <= 8
            and r["variant"] == "D"
        ]
        need(len(cases) == len({r["root_id"] for r in cases}) == 96, "historical D coverage")
        if p == "b0":
            native = {
                (g["step"], g["slot"]): (g["root_id"], g["side"])
                for n in range(1, 9)
                for g in rows(GEMMA / "M50" / f"steps/{n:02}/groups.jsonl")
                if g["variant"] == "D"
            }
            need(
                native
                == {(int(r["step"]), int(r["slot"])): (r["root_id"], r["side"]) for r in cases},
                "unmatched b0 roots or side",
            )
        scores = {
            r["arm"]: float(r["Q_pair"]) for r in dev if r["parent"] == p and int(r["step"]) == 8
        }
        comparison.append(
            dict(
                parent=p,
                dual=scores["M50"],
                single=scores["MZERO_L"],
                **{s: sum(int(r["direct_raw"]) for r in cases if r["side"] == s) for s in "CX"},
            )
        )
    for a in ARMS:
        d = [r for r in counts if r["arm"] == a]
        print(a, {k: sum(x[k] for x in d) for k in list(d[0])[4:]})
    print(comparison)
    for name, data in (("view_overlap", counts), ("probe_sign", probe), ("qwen8", comparison)):
        table(Path(out) / (name + ".csv"), data)


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
