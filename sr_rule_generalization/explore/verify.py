"""Reconcile frozen scores, candidate groups, policy updates and unassisted DEV."""

import argparse
import json
import math
from itertools import islice
from pathlib import Path
from statistics import mean

import torch

from sr_rule_generalization.diagnosis.half_readout import OLD, outcomes
from sr_rule_generalization.diagnosis.qwen import FROZEN, GEMMA, signal
from sr_rule_generalization.explore.loss import direction, layout, need, objective
from sr_rule_generalization.explore.selection import SCALES, choose
from sr_rule_generalization.formal.readout import REFERENCE, check_raw
from sr_rule_generalization.online.readout import contrast
from sr_rule_generalization.v4.paired import keyed, load, rows, sha, table

ROOT = Path("artifacts/sr_rule_gemma_explore8_20261231")
ARMS = ("MD", "MX", "SD", "SX", "PD", "PX")


def bank(branch="V"):
    tasks = {t["key"]: t for t in rows(FROZEN) if t["step"] <= 8}
    with (GEMMA / "M50/train.jsonl").open() as f:
        history = keyed([json.loads(s) for s in islice(f, 1024)], 1024)
    data = {}
    endpoints = {}
    stats = []
    for mode in "NV":
        folder = ROOT / (mode if mode == "N" else branch)
        receipt = load(folder / "done.json")
        d = receipt["identity"]
        path = folder / "answers.jsonl"
        need(
            d["origin"] == sha(GEMMA / "registration.json")
            and d["code"]
            == sha(ROOT / ("BANK.sha256" if mode == "N" or branch == "V" else "RETRY.sha256"))
            and d["role"] == mode
            and receipt["sha"] == sha(path)
            and receipt["g0"] == REFERENCE
            and load(folder / "regression.json")["passed"] == 182,
            "bank",
        )
        if mode == "V":
            need(
                receipt["layers"] > 0
                and receipt["hits"] == dict.fromkeys(tasks, receipt["layers"]),
                "exposure",
            )
        else:
            need(not receipt["layers"] and not receipt["hits"], "native")
        data[mode] = keyed(rows(path), 1024)
        for (k, i), x in data[mode].items():
            old = history[k, i]["r"]
            t = dict(
                tasks[k], prompt=old["prompt"], image_sha256=old["model_input"]["image_sha256"]
            )
            raw = x["r"]
            need(
                x["proposal"] == mode
                and x["value_scale"] == d["scale"] == (1.0 if mode == "N" else SCALES[branch])
                and raw["prompt_tensor_hash"] == old["prompt_tensor_hash"]
                and raw["old_input_id"] == old["old_input_id"]
                and raw["sampling_parameters"] == old["sampling_parameters"],
                "input",
            )
            if mode == "N" and t["step"] == 1:
                need(
                    raw["tokens"] == old["tokens"] and x["s"] == history[k, i]["s"],
                    "initial replay",
                )
            ep = check_raw(x, t, i, REFERENCE)
            endpoints[k, mode, i] = ep
            stats.append(
                dict(key=k, side=t["authority"], variant=t["variant"], proposal=mode, draw=i, **ep)
            )
    groups = []
    for k, t in tasks.items():
        for condition in "SM":
            for j, slots in enumerate(layout(condition == "M")):
                a = [endpoints[k, m, i] for m, i in slots]
                r = signal(
                    t["authority"],
                    t["variant"],
                    1,
                    [x["J"] for x in a],
                    [x["c"] for x in a],
                    [x["source"] for x in a],
                    [x["calc"] == "correct" for x in a],
                )
                groups.append(
                    dict(
                        key=k,
                        step=t["step"],
                        side=t["authority"],
                        variant=t["variant"],
                        condition=condition,
                        group=j,
                        **r,
                    )
                )
    summary = []
    for c in "SM":
        for s in "CX":
            g = [
                x for x in groups if x["condition"] == c and x["variant"] == "D" and x["side"] == s
            ]
            need(len(g) == 96 and len({x["key"] for x in g}) == 48, "D coverage")
            summary.append(
                dict(
                    condition=c,
                    side=s,
                    **{
                        k: len({x["key"] for x in g if x[k]})
                        for k in (
                            "active",
                            "both_sources",
                            "direct_raw",
                            "direct_both_calc_correct",
                        )
                    },
                    direct_groups=sum(x["direct_raw"] for x in g),
                )
            )
    valid = {m: sum(x["valid"] for x in stats if x["proposal"] == m) for m in "NV"}
    print("Valid", valid, "/1024")
    for x in summary:
        print(x)
    gate = (
        min(valid.values()) >= 922
        and min(x["direct_raw"] for x in summary if x["condition"] == "M") > 0
    )
    return data, tasks, gate, dict(candidates=stats, groups=groups, support=summary)


def verify_step(stamp, arm, n, data, tasks, refs):
    rs = stamp["records"]
    need(
        len(rs) == 16 and {r["key"] for r in rs} == {k for k, t in tasks.items() if t["step"] == n},
        "batch",
    )
    for field in ("pre", "post"):
        total = dict(C=0.0, X=0.0, bias=0.0)
        for r in rs:
            k = r["key"]
            t = tasks[k]
            idx = {}
            slots = {
                m: [idx.setdefault(tuple(data[m][k, i]["r"]["tokens"]), len(idx)) for i in range(8)]
                for m in "NV"
            }
            groups = [
                [[slots[m][i] for m, i in group], [data[m][k, i]["s"]["J_train"] for m, i in group]]
                for group in layout(arm[0] != "S")
            ]
            keep = int(arm[1] == "D" or t["authority"] == "X")
            need(
                r["groups"] == groups
                and r["slots"] == slots
                and r["keep"] == keep
                and r["side"] == t["authority"]
                and len(idx) == len(r[field]) == len(r["ref"])
                and refs.setdefault(k, r["ref"]) == r["ref"]
                and r["input_hash"] == data["N"][k, 0]["r"]["prompt_tensor_hash"]
                and (n != 1 or r["pre"] == r["ref"]),
                "source trace",
            )
            z = torch.tensor(r[field], dtype=torch.double) - torch.tensor(
                r["ref"], dtype=torch.double
            )
            z.requires_grad_()
            loss = objective(z, groups, keep)
            total[r["side"]] += float(loss.detach())
            total["bias"] += float(direction(z, slots).detach())
            if field == "pre":
                w = torch.autograd.grad(loss, z)[0]
                need(
                    torch.allclose(
                        w, torch.tensor(r["weights"], dtype=torch.double), atol=1e-10, rtol=1e-9
                    ),
                    "coefficients",
                )
        need(all(abs(total[k] - stamp[field][k]) < 1e-9 for k in total), "batch loss")
    d = stamp["diagnostics"]
    need(
        stamp["n"] == n
        and math.isfinite(stamp["norm"])
        and (arm.startswith("P") or d["proposal"] is None)
        and (
            not d["triggered"]
            or (d["proposal"] > 0 and abs(d["actual"]) < 1e-5 * (1 + d["proposal"]))
        ),
        "update",
    )
    return dict(
        arm=arm,
        n=n,
        **d,
        seconds=stamp["seconds"],
        peak=stamp["peak_GiB"],
        **{k: stamp["post"][k] - stamp["pre"][k] for k in ("C", "X", "bias")},
    )


def probe(name, readings):
    need(
        len(readings) == 64 and all(len(v) == 2 and all(map(math.isfinite, v)) for v in readings),
        "probes",
    )
    for i, metric in enumerate(("first", "digits")):
        c = [r[i] for r in readings[::2]]
        x = [r[i] for r in readings[1::2]]
        yield dict(
            arm=name,
            metric=metric,
            chart=mean(c),
            report=mean(x),
            bias=(mean(c) + mean(x)) / 2,
            gap=mean(c) - mean(x),
            both=sum(a > 0 > b for a, b in zip(c, x, strict=True)),
            order=sum(a > b for a, b in zip(c, x, strict=True)),
        )


def train(data, tasks, branch):
    dev = [x for x in rows(OLD / "pilot/records.jsonl") if x["key"].startswith("B.DEV.")]
    start = outcomes(dev, "START", 0, REFERENCE, dev)
    panels = {"START": start}
    val = load(ROOT / "validated0.json")
    need(val == load(ROOT / "validated1.json"), "worker disagreement")
    lock = val["lock"]
    need(
        lock["code"] == sha(ROOT / "TRAIN.sha256")
        and lock["selected"] == branch
        and lock["retry"] == sha(ROOT / "RETRY.sha256")
        and lock["design"] == sha(ROOT / "BANK.sha256")
        and lock["bank"]
        == {m: sha(ROOT / (m if m == "N" else branch) / "answers.jsonl") for m in "NV"}
        and lock["steps"] == 8
        and lock["reference"] == REFERENCE
        and lock["kl"] == 0.02,
        "lock",
    )
    probes = list(probe("START", val["start"]))
    steps = []
    refs = {}
    for arm in ARMS:
        folder = ROOT / arm
        policy = REFERENCE
        identity = dict(lock, arm=arm)
        for n in range(1, 9):
            s = load(folder / f"{n:02}.json")
            intent = load(folder / f"{n:02}.intent")
            need(
                s["identity"] == identity
                and s["before"] == policy
                and intent == dict(before=policy, n=n, job=s["job"]),
                "step chain",
            )
            steps.append(verify_step(s, arm, n, data, tasks, refs))
            policy = s["policy"]
        d = load(folder / "done.json")
        path = folder / "eval.jsonl"
        need(d["policy"] == policy and d["sha"] == sha(path) and d["identity"] == identity, "eval")
        panels[arm] = outcomes(rows(path), arm, 8, policy, dev)
        probes.extend(probe(arm, d["probe"]))
    pairs = [contrast(a, start) for a in panels.values()]
    pairs.extend(
        contrast(panels[a], panels[b])
        for a, b in (
            ("MD", "MX"),
            ("SD", "SX"),
            ("PD", "PX"),
            ("MD", "SD"),
            ("MX", "SX"),
            ("PD", "MD"),
            ("PX", "MX"),
        )
    )
    print("Steps", len(steps), "peak GiB", max(r["peak"] for r in steps))
    return dict(
        steps=steps, dev=[x for p in panels.values() for x in p], comparison=pairs, probes=probes
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--bank", action="store_true")
    p.add_argument("--branch", choices=tuple(SCALES), default="V")
    args = p.parse_args()
    inputs, meta, gate, tables = bank(args.branch)
    if not args.bank:
        need(gate, "proposal gate closed")
        need(args.branch == choose(load(ROOT / "gates.json")), "branch order")
        tables.update(train(inputs, meta, args.branch))
    args.output.mkdir(exist_ok=False)
    for name, items in tables.items():
        table(args.output / (name + ".csv"), items)
    print("Proposal gate", gate)
