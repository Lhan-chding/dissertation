"""Offline B24 historical controls. Run with python -m sr_rule_generalization.diagnosis.qwen.

Compare whole, fixed panels. A training slot matches the other model by frozen
case and seeds, never by answer. MAIN2 roots are held out from training.
Direct status is a post-sampling diagnostic, not randomized treatment.
"""

import argparse
import csv
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path
from statistics import mean

from sr_rule_generalization.g4u.readout import arithmetic
from sr_rule_generalization.v4.paired import load, need, rows, sha, table

BASE = Path("artifacts")
ARCHIVE = BASE / "sr_rule_feedback_20261215/SR_RULE_FINAL_DATA_20261228_194815.zip"
GEMMA = BASE / "sr_rule_gemma_b24_20261230/received"
FROZEN = BASE / "sr_rule_generalization_v2_20261229/kit/gemma_kit/locked/data/B_M50.jsonl"
OUTPUT = BASE / "sr_rule_gemma_diagnosis_20261231/qwen"
ARMS = ("M50", "MZERO_L", "F33", "F61", "C100", "C_HALF", "NOXKL", "EARLY", "MID")
PARENTS = ("b0", "b1")
# Historical continuation protocol, sr_rule_feedback.behavior.
PREFIX = {"EARLY": "M50", "MID": "MZERO_L"}
SOURCE = {
    "chart": "C",
    "report": "X",
    "other": "OTHER",
    "mixed": "MIXED",
    "unknown": "INVALID",
    "equivalent": "equivalent",
}


def read(z, path):
    with z.open(path) as f:
        yield from csv.DictReader(io.TextIOWrapper(f))


def signal(side, variant, keep, j, c, sources, correct):
    """Same J/c numerator and strict direct test as formal.readout.check_group."""
    need(
        len(j) == len(c) == len(sources) == len(correct) == 8
        and set(j + c) <= {0, 1}
        and keep in (0, 1),
        "G8",
    )
    triples = list(zip(j, c, sources, strict=True))
    num = 8 * sum(x * y for x, y, _ in triples) - sum(j) * sum(c)
    wins = [i for i, (x, y, s) in enumerate(triples) if x == y == 1 and s == side]
    losses = [i for i, (x, _, s) in enumerate(triples) if s in {"C", "X"} and s != side and not x]
    both = {"C", "X"} <= set(sources)
    direct = int(variant == "D" and both and num > 0 and bool(wins and losses))
    clean = int(any(correct[i] for i in wins) and any(correct[i] for i in losses))
    return dict(
        eligible=keep,
        active=int(keep and 0 < sum(j) < 8),
        positive=keep * (num > 0),
        both_sources=int(both),
        direct_raw=direct,
        direct_kept=keep * direct,
        direct_both_calc_correct=keep * direct * clean,
        rewarded_misses=sum(x > y for x, y, _ in triples),
    )


def check_answers(group, records, frozen):
    """Validate archived scores. Recompute only self-consistency of bound arithmetic."""
    j, c, s, requests = [json.loads(group[k]) for k in ("J", "c", "source", "request_ids")]
    known = json.loads(group["c_known"])
    calc = []
    for i, (score, raw) in enumerate(records):
        # The archive labels every E slot equivalent, even if c_known is false.
        src = (
            "equivalent"
            if group["variant"] == "E"
            else score.get("source", SOURCE[score["source_class"]])
        )
        need(
            raw["request_id"] == score["request_id"] == requests[i]
            and int(raw["draw"]) == i
            and raw["root_id"] == group["root_id"]
            and str(raw["group_seed"]) == group["group_seed"]
            and score["c_known"] == known[i]
            and (score["J_train"], score["c_strict"], src) == (j[i], c[i], s[i]),
            f"archived draw {requests[i]}",
        )
        if frozen is not None:
            need(
                str(raw["draw_seed"]) == frozen["draw_seeds"][i]
                and all(
                    str(frozen[k]) == group[k]
                    for k in ("group_seed", "case_id", "authority", "variant", "step", "slot")
                )
                and frozen["old_input_id"] == group["input_id"],
                "mismatched b0 slot",
            )
        ok = False
        if s[i] in {"C", "X"}:
            obj = json.loads(raw["full_text"], parse_float=str)
            names = [b["category"] for b in obj["bindings"]]
            need(len(set(names)) == len(names) == int(group["structure"][1]), "ambiguous operands")
            ok = arithmetic(obj, names, group["aggregate"])[1] == "correct"
        calc.append(ok)
    result = signal(group["authority"], group["variant"], int(group["policy_keep"]), j, c, s, calc)
    need(
        result["active"] == int(int(group["n_nonzero"]) > 0)
        and result["both_sources"] == int(group["both_sources"]),
        "feedback ledger",
    )
    return dict(**result, unknown=known.count(False))


def training(z, frozen):
    groups = defaultdict(dict)
    for g in read(z, "02_Training/group_feedback.csv"):
        if g["task"] != "B" or g["arm"].endswith("_48"):
            continue
        key = (int(g["step"]), int(g["slot"]))
        run = groups[g["parent"], g["arm"]]
        need(key not in run, "duplicate slot")
        run[key] = g
    need(set(groups) == {(p, a) for p in PARENTS for a in ARMS}, "arms")
    checked = {}
    for (p, a), run in groups.items():
        start = 9 if a in PREFIX else 1
        need(set(run) == {(t, i) for t in range(start, 25) for i in range(16)}, "training coverage")
        with z.open(f"02_Training/responses/B/B_{p}_{a}.jsonl") as f:
            for (step, slot), g in sorted(run.items()):
                items = [json.loads(next(f)) for _ in range(8)]
                ref = frozen[g["root_id"]] if (p, a) == ("b0", "M50") else None
                data = check_answers(g, [(x["s"], x["r"]) for x in items], ref)
                checked[p, a, step, slot] = dict(
                    source_arm=a,
                    step=step,
                    slot=slot,
                    root_id=g["root_id"],
                    side=g["authority"],
                    variant=g["variant"],
                    **data,
                )
            need(next(f, None) is None, "extra response")
    for p, a in groups:
        for step in range(1, 25):
            src = PREFIX.get(a, a) if step <= 8 else a
            for slot in range(16):
                yield dict(parent=p, arm=a, **checked[p, src, step, slot])


def summary(data):
    return dict(
        n=len(data),
        **{
            k: sum(r[k] for r in data)
            for k in (
                "eligible",
                "active",
                "positive",
                "both_sources",
                "direct_raw",
                "direct_kept",
                "direct_both_calc_correct",
                "rewarded_misses",
                "unknown",
            )
        },
        **{"direct_" + s: sum(r["direct_kept"] for r in data if r["side"] == s) for s in "CX"},
    )


def dev_windows(z, paths):
    dev = {
        (r["parent"], r["arm"], int(r["step"])): r
        for r in read(z, "03_Evaluation/DEV_trajectories.csv")
        if r["task"] == "B"
    }
    for (p, a), data in paths.items():
        for t in range(2, 25, 2):
            d = dev[p, a, t]
            part = [r for r in data if t - 2 < r["step"] <= t]
            need(
                {r["source_arm"] for r in part} == {d["source_arm"]} and int(d["n_roots"]) == 32,
                "DEV path",
            )
            yield dict(
                parent=p,
                arm=a,
                step=t,
                **summary(part),
                pC=d["pC"],
                pX=d["pX"],
                Q_pair=d["Q_pair"],
                prev_Q_pair=dev[p, a, t - 2]["Q_pair"],
            )


def evaluate(draws, n, k):
    need(len(draws) == n * 2 * k, "panel size")
    roots = {r for r, _, _ in draws}
    need(len(roots) == n, "root count")
    data = []
    for r in sorted(roots):
        sides = [[int(draws[r, s, i]["target"]) for i in range(k)] for s in "CX"]
        c, x = map(mean, sides)
        data.append(
            dict(
                root_id=r,
                pC=c,
                pX=x,
                Q_ind=c * x,
                Q_pair=mean(a * b for a, b in zip(*sides, strict=True)),
            )
        )
    return {k: mean(r[k] for r in data) for k in ("pC", "pX", "Q_ind", "Q_pair")}


def panel(z, gemma, paths):
    with (gemma / "results/g.csv").open() as f:
        keys = {
            (r["root_id"], r["authority"], int(r["draw"])): r["draw_seed"]
            for r in csv.DictReader(f)
            if r["arm"] == "START"
        }
    need(len(keys) == 512, "Gemma panel")
    endpoints = {
        (r["parent"], r["arm"]): r
        for r in read(z, "03_Evaluation/MAIN2_endpoints.csv")
        if r["task"] == "B" and int(r["step"]) <= 24
    }
    for p in PARENTS:
        draws = defaultdict(dict)
        for r in read(z, f"03_Evaluation/draw_index/MAIN2_B_{p}.csv"):
            if int(r["step"]) > 24:
                continue
            run = draws[r["arm"]]
            key = (r["root_id"], r["authority"], int(r["draw"]))
            need(key not in run and r["target"] in {"0", "1"}, "MAIN2 draw")
            run[key] = r
        need(set(draws) == {"START", *ARMS}, "MAIN2 arms")
        for a, run in draws.items():
            full = evaluate(run, 256, 4)
            need(all(float(endpoints[p, a][k]) == v for k, v in full.items()), "MAIN2 score")
            need(all(run[k]["draw_seed"] == s for k, s in keys.items()), "MAIN2 random stream")
            matched = evaluate({k: run[k] for k in keys}, 128, 2)
            yield dict(
                parent=p,
                arm=a,
                **summary(paths.get((p, a), [])),
                **full,
                **{"matched_" + k: v for k, v in matched.items()},
            )


def paired(gemma, data):
    q = {r["root_id"]: r for r in data}
    gs = [r for r in rows(gemma / "results/g_train.jsonl") if r["arm"] == "M50"]
    need(len(gs) == len(q) == 384 and {r["root_id"] for r in gs} == set(q), "train overlap")
    for g in gs:
        r = q[g["root_id"]]
        need(all(r[k] == g[k] for k in ("side", "variant", "step", "slot")), "train schedule")
        yield dict(
            **{k: r[k] for k in ("step", "slot", "root_id", "side", "variant")},
            qwen_active=r["active"],
            gemma_active=int(0 < sum(g["J"]) < 8 and g["policy_keep"]),
            qwen_positive=r["positive"],
            gemma_positive=int(g["association_num"] > 0 and g["policy_keep"]),
            qwen_direct=r["direct_kept"],
            gemma_direct=g["direct_kept"],
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--gemma", type=Path, default=GEMMA)
    parser.add_argument("--frozen", type=Path, default=FROZEN)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    need(
        sha(args.frozen)
        == load(args.gemma / "plan/plan.json")["sources"]["locked/data/B_M50.jsonl"],
        "freeze",
    )
    paths = defaultdict(list)
    with zipfile.ZipFile(args.archive) as z:
        data = list(training(z, {r["root_id"]: r for r in rows(args.frozen)}))
        for r in data:
            paths[r["parent"], r["arm"]].append(r)
        dev = list(dev_windows(z, paths))
        scores = list(panel(z, args.gemma, paths))
    join = list(paired(args.gemma, paths["b0", "M50"]))
    args.out.mkdir(exist_ok=True, parents=True)
    for name, output in [
        ("groups", data),
        ("dev", dev),
        ("summary", scores),
        ("paired_train", join),
    ]:
        table(args.out / (name + ".csv"), output)


if __name__ == "__main__":
    main()
