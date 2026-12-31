"""Inspect native binding alternatives without giving partial credit."""

import csv
from collections import Counter
from fractions import Fraction

from sr_rule_generalization.diagnosis.qwen import FROZEN, GEMMA, OUTPUT, signal
from sr_rule_generalization.g4u.readout import endpoint
from sr_rule_generalization.v4.paired import keyed, load, need, rows, sha, table

OUT = OUTPUT.parent
ARMS = ("M50", "MZERO_C")


def classify(t, item):
    task, side = t["private_case"]["task"], t["authority"]
    world = task["world"]
    sources = {
        "C": dict(zip(world["categories"], world["series"]["Beta"], strict=True)),
        "X": task["report_beta"],
    }
    names = task["query"]["selected_categories"]
    schema = {"selected": names, "aggregate": task["query"]["aggregate"]}
    v = t.get("variant", "D")
    r = endpoint(item, schema, side + v)
    opp = "X" if side == "C" else "C"
    n = len(names)
    if r["operands"] is None:
        pattern = "?" * n
    else:
        operands = map(Fraction, r["operands"].split("|"))
        pattern = "".join(
            "T" if x == sources[side][k] else "O" if x == sources[opp][k] else "-"
            for x, k in zip(operands, names, strict=True)
        )
    if v == "D" and r["source"] in ("C", "X"):
        need(pattern == ("T" if r["source"] == side else "O") * n, "misaligned values")
    return dict(
        source=r["source"],
        hit=r["c"],
        J=r["J"],
        calc=r["calc"],
        pattern=pattern,
        target=pattern.count("T"),
        opposite=pattern.count("O"),
        k=n,
    )


def group(g, items):
    side = g["side"]
    s = [r["source"] for r in items]
    need(g["c"] == [r["hit"] for r in items] and g["J"] == [r["J"] for r in items], "score")
    res = signal(
        side,
        g["variant"],
        g["policy_keep"],
        g["J"],
        g["c"],
        s,
        [r["calc"] == "correct" for r in items],
    )
    need(g["direct_kept"] == res["direct_kept"], "direct classification")
    losers = [r for r in items if not r["J"]]
    has_alt = any(r["opposite"] > 0 for r in losers)
    if not res["active"]:
        label = "inactive"
    elif g["variant"] == "E":
        label = "equivalent"
    elif g["direct_kept"]:
        label = "direct"
    elif g["association_num"] > 0:
        label = "partial" if has_alt else "other"
    else:
        label = "unassociated"
    return dict(
        arm=g["arm"],
        step=g["step"],
        slot=g["slot"],
        side=side,
        variant=g["variant"],
        key=g["input_key"],
        k=items[0]["k"],
        keep=g["policy_keep"],
        label=label,
        active=res["active"],
        both=g["both_sources"],
        direct=g["direct_kept"],
        clean=res["direct_both_calc_correct"],
        all_win=int(all(g["J"])),
        all_lose=int(not any(g["J"])),
        never_target=int(not any(g["c"])),
        all_target=int(all(g["c"])),
        all_opposite=int(set(s) == ({"X"} if side == "C" else {"C"})),
        has_opposite=int(("X" if side == "C" else "C") in s),
        same_text=int(len({r["text"] for r in items}) == 1),
        patterns=" ".join(r["pattern"] for r in items),
        calc_only=int(all(g["c"]) and all(r["calc"] == "wrong" for r in losers) and bool(losers)),
        clean_alt=int(
            label in ("direct", "partial")
            and any(r["opposite"] and r["calc"] == "correct" for r in losers)
            and any(r["hit"] and r["J"] and r["calc"] == "correct" for r in items)
        ),
    )


def training(data):
    for arm in ARMS:
        raw = keyed(rows(GEMMA / arm / "train.jsonl"), 3072)
        gs = [g for g in rows(GEMMA / "results/g_train.jsonl") if g["arm"] == arm]
        need({g["input_key"] for g in gs} == set(data) and len(gs) == 384, "training keys")
        for g in gs:
            key = g["input_key"]
            t = data[key]
            samples = []
            for i in range(8):
                r = raw[key, i]
                need(str(r["r"]["draw_seed"]) == t["draw_seeds"][i], "train seed")
                samples.append(dict(**classify(t, r), text=r["r"]["full_text"]))
            yield group(g, samples)


def transitions(data):
    with (GEMMA / "results/g.csv").open() as f:
        recorded = {(r["arm"], r["key"], int(r["draw"])): r for r in csv.DictReader(f)}
    need(len(recorded) == 1536, "panel")
    panels = {}
    for arm in (*ARMS, "START"):
        file = "results/START.jsonl" if arm == "START" else arm + "/eval.jsonl"
        panels[arm] = keyed(rows(GEMMA / file), 512)
    for key, i in sorted(panels["START"]):
        t = data[key]
        states = {}
        for arm, panel in panels.items():
            r = panel[key, i]
            rec = recorded[arm, key, i]
            s = classify(t, r)
            need(
                str(r["r"]["draw_seed"]) == t["seeds"][i] == rec["draw_seed"]
                and int(rec["target"]) == s["hit"]
                and rec["calc"] == s["calc"]
                and rec["source"] == s["source"],
                "panel pairing",
            )
            states[arm] = s
        for earlier in ("MZERO_C", "START"):
            a, b = states[earlier], states["M50"]
            change = b["hit"] - a["hit"]
            wrong = a if change == 1 else b
            kind = "unchanged"
            if change:
                kind = (
                    "full"
                    if wrong["source"] in {"C", "X"}
                    else "partial"
                    if wrong["opposite"]
                    else "missing"
                    if "?" in wrong["pattern"]
                    else "other"
                )
            yield dict(
                key=key,
                draw=i,
                root=t["root_id"],
                side=t["authority"],
                k=b["k"],
                earlier=earlier,
                change=change,
                kind=kind,
                both_calc=int(a["calc"] == b["calc"] == "correct"),
                pre=a["pattern"],
                post=b["pattern"],
                pre_source=a["source"],
                post_source=b["source"],
            )


def main():
    locked = load(GEMMA / "plan/plan.json")["sources"]

    def index(name):
        file = FROZEN.parent / name
        need(sha(file) == locked["locked/data/" + name], "frozen task")
        return {t["key"]: t for t in rows(file)}

    groups = list(training(index("B_M50.jsonl")))
    pairs = list(transitions(index("B_MAIN2.jsonl")))
    for arm in ARMS:
        for side in "CX":
            g = [r for r in groups if r["arm"] == arm and r["side"] == side and r["variant"] == "D"]
            print(
                arm,
                side,
                len(g),
                Counter(r["label"] for r in g),
                {
                    k: sum(r[k] for r in g)
                    for k in (
                        "both",
                        "direct",
                        "clean",
                        "all_win",
                        "all_lose",
                        "never_target",
                        "all_target",
                        "all_opposite",
                        "has_opposite",
                        "same_text",
                        "calc_only",
                        "clean_alt",
                    )
                },
            )
    for earlier in ("MZERO_C", "START"):
        for side in "CX":
            a = [r for r in pairs if r["earlier"] == earlier and r["side"] == side and r["change"]]
            print(earlier, side, Counter((r["change"], r["kind"], r["both_calc"]) for r in a))
    OUT.mkdir(exist_ok=True, parents=True)
    table(OUT / "support.csv", groups)
    table(OUT / "transitions.csv", pairs)


if __name__ == "__main__":
    main()
