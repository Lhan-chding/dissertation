"""Compare the 200 sealed G4F draws with a single post-update replay.

All scores, including the source of the final bindings, are native. The extra
arithmetic check uses the requested operation on the model's actual operands.
It never gives credit, imputes unknowns or modifies a score. G is in-sample.
"""

import argparse
import json
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

from sr_rule_generalization.v4.paired import keyed, load, need, rows, sha, table

BASE = "80123c350066d211c1afe4c634cd2000a4518c1733668c011187c742a9da8b32"
AUDIT = "b06780e48cbed68c0189debf51836eb1696fd49f56ccd2d770d967c09441992d"
SOURCES = ("C", "X", "OTHER", "MIXED", "INVALID", "equivalent")
PHASES = ("pre", "post")
PAIRED = (
    "model_input",
    "model_snapshot",
    "old_input_id",
    "assistant_prefill",
    "prompt",
    "prompt_tensor_hash",
    "sampling_parameters",
    "group_size",
    "group_row_index",
    "group_seed",
    "draw_seed",
    "seed",
    "seed_semantics",
    "reference_sha256",
)


def number(value):
    """Conservative diagnostic grammar for integers, decimals and fractions."""
    text = str(value)
    if not re.fullmatch(r"-?[0-9]{1,100}(?:[./][0-9]{1,100})?", text):
        raise ValueError("unreadable numeric field")
    return Fraction(text)


def arithmetic(obj, names, operation):
    """Compare category-aligned operands independent of entry order or label text."""
    bindings = obj.get("bindings")
    if not isinstance(bindings, list) or len(bindings) != len(names):
        return None, "no_operands"
    try:
        by_name = {b["category"]: number(b["operand"]) for b in bindings}
        values = tuple(by_name[name] for name in names)
    except (KeyError, ValueError, TypeError, ArithmeticError):
        return None, "no_operands"
    operands = "|".join(map(str, values))
    if obj.get("aggregate") != operation:
        return operands, "wrong_operation"
    try:
        answer = number(obj.get("answer"))
    except (ValueError, ArithmeticError):
        return operands, "unreadable_answer"
    expected = sum(values) / (len(names) if operation == "mean" else 1)
    return operands, "correct" if answer == expected else "wrong"


def endpoint(item, schema, cell):
    s, r = item["s"], item["r"]
    need(
        s["source"] in SOURCES
        and all(s[k] in (0, 1) for k in ("c_strict", "J_train", "J_eval", "json_valid"))
        and r["generation_status"] == "COMPLETE"
        and not r["technical_validation_errors"]
        and r["adapter_identity"] == r["policy_sha256"],
        "inconsistent native record",
    )
    if cell.endswith("D"):
        need(
            s["source"] != "equivalent" and s["c_strict"] == int(s["source"] == cell[0]),
            "inconsistent conflict source",
        )
    obj = json.loads(r["full_text"], parse_float=str) if s["json_valid"] else {}
    operands, calc = arithmetic(obj, schema["selected"], schema["aggregate"])
    return dict(
        source=s["source"],
        known=int(s["c_known"]),
        c=s["c_strict"],
        J=s["J_train"],
        J_eval=s["J_eval"],
        valid=s["json_valid"],
        truncated=int(r["truncated"]),
        operands=operands,
        calc=calc,
    )


def contrast(a, b, cells):
    key, x, y = a["key"], a["r"], b["r"]
    need(
        all(x[k] == y[k] for k in PAIRED)
        and x["reference_sha256"] == x["policy_sha256"]
        and a["model"] == b["model"]
        and a["g0_sha256"] == b["g0_sha256"]
        and a["s"]["version"] == b["s"]["version"],
        f"unpaired request {key}",
    )
    block = "G" if key in cells else key.split(".")[1]
    prompt = x["prompt"].splitlines()
    schema = json.loads(prompt[-2])
    side = {"CHART": "C", "REPORT": "X"}[prompt[-1].split()[-1]]
    cell = cells.get(key, side + "D")
    need(cell[0] == side and schema["aggregate"] in ("mean", "sum"), "wrong public cue")
    pre, post = endpoint(a, schema, cell), endpoint(b, schema, cell)
    same = pre["operands"] is not None and pre["operands"] == post["operands"]
    # Neither the chart-only ablation nor equal-value questions distinguish two sources.
    switch = (
        block != "ONLY" and cell.endswith("D") and {pre["source"], post["source"]} == {"C", "X"}
    )
    return dict(
        key=key,
        draw=a["draw"],
        block=block,
        cell=cell,
        operation=schema["aggregate"],
        image=x["model_input"]["image_sha256"],
        group_seed=x["group_seed"],
        draw_seed=x["draw_seed"],
        same_text=int(x["full_text"] == y["full_text"]),
        same_operands=int(same),
        switch=int(switch),
        **{
            f"{stage}_{k}": v
            for stage, state in zip(PHASES, (pre, post), strict=True)
            for k, v in state.items()
        },
    )


def summary(draws):
    result = dict(n=len(draws))
    for p in PHASES:
        for k in ("known", "valid", "truncated", "c", "J", "J_eval"):
            result[p + "_" + k] = sum(r[p + "_" + k] for r in draws)
        for k in SOURCES:
            result[p + "_source_" + k] = sum(r[p + "_source"] == k for r in draws)
        for k in ("correct", "wrong", "no_operands", "unreadable_answer", "wrong_operation"):
            result[p + "_calc_" + k] = sum(r[p + "_calc"] == k for r in draws)
            result[p + "_bound_" + k] = sum(r[p + "_c"] and r[p + "_calc"] == k for r in draws)
    for k in ("same_text", "same_operands", "switch"):
        result[k] = sum(r[k] for r in draws)
    result["same_operands_evaluable"] = sum(
        r["same_operands"] and {r["pre_calc"], r["post_calc"]} <= {"wrong", "correct"}
        for r in draws
    )
    for direction, x, y in (("gain", "pre", "post"), ("loss", "post", "pre")):
        for k in ("c", "J"):
            result[k + "_" + direction] = sum(r[x + "_" + k] < r[y + "_" + k] for r in draws)
        result["switch_" + direction] = sum(r["switch"] and r[y + "_c"] for r in draws)
        result["same_operands_calc_" + direction] = sum(
            r["same_operands"] and r[x + "_calc"] == "wrong" and r[y + "_calc"] == "correct"
            for r in draws
        )
        result["stable_c_J_" + direction] = sum(
            r[x + "_c"] and r[y + "_c"] and r[x + "_J"] < r[y + "_J"] for r in draws
        )
    return result


def dev_pairs(draws):
    index = {r["key"]: r for r in draws if r["block"] == "DEV"}
    result = []
    for i in range(0, 64, 2):
        a, b = index[f"B.DEV.{i:04}"], index[f"B.DEV.{i + 1:04}"]
        need(
            a["image"] == b["image"]
            and a["operation"] == b["operation"]
            and (a["cell"], b["cell"]) == ("CD", "XD"),
            "DEV pair mismatch",
        )
        row = dict(C=a["key"], X=b["key"], operation=a["operation"])
        for stage in PHASES:
            left, right = (r[stage + "_source"] for r in (a, b))
            row[stage + "_sources"] = left + "|" + right
            for k in ("c", "J", "known"):
                row[stage + "_both_" + k] = a[stage + "_" + k] * b[stage + "_" + k]
        result.append(row)
    return result


def ablation(draws):
    index = {r["key"]: r for r in draws if r["block"] == "DEV"}
    result = []
    for r in draws:
        if r["block"] != "ONLY":
            continue
        dev = index[r["key"].replace(".ONLY.", ".DEV.")]
        need(
            dev["image"] == r["image"] and dev["operation"] == r["operation"], "ONLY pair mismatch"
        )
        result.append(
            dict(
                DEV=dev["key"],
                ONLY=r["key"],
                operation=r["operation"],
                **{
                    f"{stage}_{item['block']}_{k}": item[stage + "_" + k]
                    for stage in PHASES
                    for item in (dev, r)
                    for k in ("c", "J", "calc")
                },
            )
        )
    return result


def run(before, after, out):
    folder = before / "G4F"
    path = folder / "pilot/records.jsonl"
    need(sha(path) == BASE and sha(folder / "audit.json") == AUDIT, "wrong G4F parent")
    cells = {g["key"]: g["cell"] for g in load(folder / "audit.json")["groups"]}
    old, new = keyed(rows(path), 200), keyed(rows(after), 200)
    need(old.keys() == new.keys(), "different keys")
    policies = {r["r"]["policy_sha256"] for r in new.values()}
    need(
        len(policies) == 1 and policies.isdisjoint({r["r"]["policy_sha256"] for r in old.values()}),
        "expected one changed policy",
    )
    draws = [contrast(a, new[key], cells) for key, a in old.items()]
    pairs = dev_pairs(draws)
    only = ablation(draws)
    totals = []
    for block in ("ALL", "DEV", "ONLY", "G"):
        subset = [r for r in draws if block == "ALL" or r["block"] == block]
        for cell in ["ALL", *sorted({r["cell"] for r in subset} if block in ("G", "DEV") else ())]:
            for op in ("ALL", "mean", "sum"):
                selected = [
                    r
                    for r in subset
                    if cell in ("ALL", r["cell"]) and op in ("ALL", r["operation"])
                ]
                if selected:
                    totals.append(dict(block=block, cell=cell, operation=op, **summary(selected)))
    groups = []
    for key, cell in sorted(cells.items()):
        group = [r for r in draws if r["key"] == key]
        need(len(group) == 8, "G8 coverage")
        item = dict(key=key, cell=cell, operation=group[0]["operation"], **summary(group))
        for stage in PHASES:
            item[stage + "_mixed_J"] = int(0 < item[stage + "_J"] < 8)
            item[stage + "_both_sources"] = int(
                bool(item[stage + "_source_C"] and item[stage + "_source_X"])
            )
            item[stage + "_assoc_num"] = 8 * sum(
                r[stage + "_J"] * r[stage + "_c"] for r in group
            ) - (item[stage + "_J"] * item[stage + "_c"])
        groups.append(item)
    transitions = Counter(
        (r["block"], r["cell"], r["operation"], r["pre_source"], r["post_source"]) for r in draws
    )
    info = dict(
        before=BASE,
        after=sha(after),
        policy=next(iter(policies)),
        n=len(draws),
        dev_pairs=len(pairs),
        dev_transitions=dict(Counter(r["pre_sources"] + " -> " + r["post_sources"] for r in pairs)),
    )
    out.mkdir(parents=True, exist_ok=False)
    table(out / "draws.csv", draws)
    table(out / "dev_pairs.csv", pairs)
    table(out / "groups.csv", groups)
    table(out / "only.csv", only)
    table(out / "summary.csv", totals)
    table(
        out / "transitions.csv",
        [
            dict(block=b, cell=c, operation=op, pre=x, post=y, n=n)
            for (b, c, op, x, y), n in sorted(transitions.items())
        ],
    )
    (out / "comparison.json").write_text(json.dumps(info, indent=2) + "\n")
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("before", "after", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(run(**vars(parser.parse_args())))
