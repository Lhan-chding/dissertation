"""Independent reconciliation of candidate coverage, updates and unassisted DEV draws."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

import torch

from sr_rule_generalization.diagnosis.half_readout import OLD, outcomes, paired
from sr_rule_generalization.diagnosis.qwen import signal
from sr_rule_generalization.diagnosis.support import FROZEN, GEMMA, classify
from sr_rule_generalization.formal.readout import REFERENCE
from sr_rule_generalization.repair.design import direct, layout, need, proposal
from sr_rule_generalization.repair.objective import objective
from sr_rule_generalization.v4.paired import keyed, load, rows, sha, table

DEFAULT = Path("artifacts/sr_rule_gemma_repair8_20261231")
ARMS = ("S", "SP", "M", "MP", "MX")


def verify_answers(root):
    native = keyed(rows(GEMMA / "M50/train.jsonl"), 3072)
    tasks = {t["key"]: t for t in rows(FROZEN) if t["step"] <= 8}
    need(len(tasks) == 128, "fixed questions")
    need(
        sha(FROZEN) == load(GEMMA / "plan/plan.json")["sources"]["locked/data/B_M50.jsonl"],
        "freeze",
    )
    answers = {}
    for s in "CX":
        folder = root / s
        rec = load(folder / "done.json")
        need(
            rec["sha"] == sha(folder / "answers.jsonl")
            and rec["g0"] == REFERENCE
            and rec["identity"]["code"] == sha(root / "BANK.sha256"),
            "proposal receipt",
        )
        data = keyed(rows(folder / "answers.jsonl"), 1024)
        for (k, i), x in data.items():
            raw = x["r"]
            base = native[k, i]["r"]
            need(
                k in tasks
                and i in range(8)
                and raw["group_row_index"] == i
                and raw["policy_sha256"] == raw["reference_sha256"] == REFERENCE
                and raw["prompt"] == proposal(base["prompt"], s)
                and raw["model_input"]["image_sha256"] == base["model_input"]["image_sha256"]
                and raw["generation_status"] == "COMPLETE"
                and not raw["technical_validation_errors"]
                and raw["full_text"] == "{" + raw["generated_text"]
                and all(
                    raw[f] == base[f]
                    for f in (
                        "group_seed",
                        "draw_seed",
                        "sampling_parameters",
                        "assistant_prefill",
                        "group_size",
                    )
                ),
                "candidate mismatch",
            )
            answers[k, s, i] = x
    return answers, tasks, native


def groups(answers, tasks):
    records = []
    for code in ("S", "M"):
        for k, t in tasks.items():
            for group, slots in enumerate(layout(code == "M")):
                xs = [answers[k, s, i] for s, i in slots]
                checks = [classify(t, x) for x in xs]
                j = [r["J"] for r in checks]
                stats = signal(
                    t["authority"],
                    t["variant"],
                    1,
                    j,
                    [r["hit"] for r in checks],
                    [r["source"] for r in checks],
                    [r["calc"] == "correct" for r in checks],
                )
                need(
                    stats["direct_kept"]
                    == direct(t["authority"], t["variant"], [x["s"] for x in xs]),
                    "direct mismatch",
                )
                records.append(
                    dict(
                        code=code,
                        key=k,
                        group=group,
                        side=t["authority"],
                        variant=t["variant"],
                        wins=sum(j),
                        pairs=sum(j) * (8 - sum(j)),
                        sources="|".join(r["source"] for r in checks),
                        invalid=sum(1 - x["s"]["json_valid"] for x in xs),
                        **stats,
                    )
                )
    return records


def coverage(records):
    for code in "SM":
        for side in "CX":
            g = [
                r
                for r in records
                if r["code"] == code and r["side"] == side and r["variant"] == "D"
            ]
            need(len(g) == 96 and len({r["key"] for r in g}) == 48, "conflict panel")
            yield dict(
                code=code,
                side=side,
                groups=len(g),
                questions=48,
                active=sum(r["active"] for r in g),
                pairs=sum(r["pairs"] for r in g),
                direct=sum(r["direct_kept"] for r in g),
                direct_questions=len({r["key"] for r in g if r["direct_kept"]}),
                clean=sum(r["direct_both_calc_correct"] for r in g),
                clean_questions=len({r["key"] for r in g if r["direct_both_calc_correct"]}),
            )


def verify_step(rec, arm, answers, tasks, native):
    before = Counter()
    after = Counter()
    pairs = Counter()
    need(
        len(rec["records"]) == 16
        and {r["key"] for r in rec["records"]}
        == {k for k, t in tasks.items() if t["step"] == rec["n"]},
        "batch coverage",
    )
    for r in rec["records"]:
        k = r["key"]
        side = tasks[k]["authority"]
        need(
            side == r["side"] and r["input_hash"] == native[k, 0]["r"]["prompt_tensor_hash"],
            "training prompt",
        )
        idx = {}
        expected = []
        for slots in layout(arm.startswith("M")):
            xs = [answers[k, s, i] for s, i in slots]
            ids = [idx.setdefault(tuple(x["r"]["tokens"]), len(idx)) for x in xs]
            expected.append([ids, [x["s"]["J_train"] for x in xs]])
        need(
            r["groups"] == expected
            and len(idx) == len(r["pre"]) == len(r["post"]) == len(r["ref"]),
            "objective rows",
        )
        ref = torch.tensor(r["ref"], dtype=torch.float64)
        z = (torch.tensor(r["pre"], dtype=torch.float64) - ref).requires_grad_()
        loss, num = objective(z, expected)
        post, _ = objective(torch.tensor(r["post"], dtype=torch.float64) - ref, expected)
        w = torch.autograd.grad(loss, z)[0]
        need(
            num == r["pairs"]
            and (rec["n"] != 1 or r["pre"] == r["ref"])
            and torch.allclose(
                w, torch.tensor(r["weights"], dtype=torch.float64), atol=1.0e-12, rtol=1.0e-9
            ),
            "DPO weights",
        )
        pairs[side] += num
        before[side] += float(loss.detach())
        after[side] += float(post)
    for side in "CX":
        need(
            abs(before[side] - rec["pre"][side]) < 1e-10
            and abs(after[side] - rec["post"][side]) < 1e-10,
            "training losses",
        )
    d = rec["diagnostics"].copy()
    if arm == "MB":
        trials = d.pop("trials")
        need(
            1 <= len(trials) <= 7
            and trials[-1]["factor"] == d["factor"]
            and trials[-1]["loss"] == rec["post"],
            "backtrack history",
        )
        for j, trial in enumerate(trials):
            need(
                trial["factor"] == (2 ** (-j) if j < 6 else 0.0)
                and all(math.isfinite(v) for v in trial["loss"].values())
                and all(trial["loss"][s] <= rec["pre"][s] for s in "CX") == (j == len(trials) - 1),
                "backtrack acceptance",
            )
    else:
        d["factor"] = None
    need(
        d["projection"] == arm.endswith("P")
        and all(math.isfinite(v) for v in d.values() if v is not None),
        "gradient",
    )
    for side in "cx":
        if d["projection"]:
            need(
                d["post_" + side] <= (d["proposed_norm"] * 1e-5 + 1e-11) * d[side + "_norm"],
                "residual",
            )
        elif arm != "MB":
            need(d["adjustment"] == 0, "unexpected projection")
    return dict(
        arm=arm,
        n=rec["n"],
        c_pairs=pairs["C"],
        x_pairs=pairs["X"],
        c_delta=after["C"] - before["C"],
        x_delta=after["X"] - before["X"],
        seconds=rec["seconds"],
        peak=rec["peak_GiB"],
        **d,
    )


def verify_runs(root, a, tasks, native, follow=False):
    lock = load(root / "validated0.json")
    need(
        lock == load(root / "validated1.json")
        and lock["code"] == sha(root / "TRAIN.sha256")
        and lock["bank"] == {s: sha(root / s / "answers.jsonl") for s in "CX"},
        "bank identity",
    )
    dev = [x for x in rows(OLD / "pilot/records.jsonl") if x["key"].startswith("B.DEV.")]
    panels = {"START": outcomes(dev, "START", 0, REFERENCE, dev)}
    steps = []
    reference = {}
    for arm in (*ARMS, "MB", "MC") if follow else ARMS:
        folder = root / arm
        done = load(folder / "done.json")
        identity = dict(lock, arm=arm)
        if arm in ("MB", "MC"):
            identity["follow"] = sha(root / "FOLLOW.sha256")
        need(
            done["identity"] == identity and done["sha"] == sha(folder / "eval.jsonl"),
            "arm identity",
        )
        prior = REFERENCE
        for n in range(1, 9):
            rec = load(folder / f"{n:02}.json")
            need(
                rec["n"] == n and rec["before"] == prior and rec["identity"] == done["identity"],
                "chain",
            )
            for r in rec["records"]:
                tokens = {}
                for slots in layout(arm.startswith("M")):
                    for role, i in slots:
                        seq = tuple(a[r["key"], role, i]["r"]["tokens"])
                        tokens.setdefault(seq, len(tokens))
                for seq, j in tokens.items():
                    known = reference.setdefault((r["key"], seq), r["ref"][j])
                    need(known == r["ref"][j], "reference drift across arms")
            prior = rec["policy"]
            steps.append(verify_step(rec, arm, a, tasks, native))
        need(prior == done["policy"], "endpoint")
        panels[arm] = outcomes(rows(folder / "eval.jsonl"), arm, 8, prior, dev)
    if follow:
        # No learned gating or use of answer quality. The role is the public instruction.
        panels["ROUTED"] = [
            dict(panels[arm][i], arm="ROUTED") for i, arm in enumerate(["MC", "MX"] * 32)
        ]
    return panels, steps


def summary(panels, steps):
    for arm, panel in panels.items():
        s = [r for r in steps if r["arm"] == arm]
        a = paired(panel, panels["START"])
        yield dict(
            arm=arm,
            chart=a["C"],
            report=a["X"],
            both=a["both"],
            strict_both=a["strict_both"],
            strict=sum(r["strict"] for r in panel),
            j=sum(r["J"] for r in panel),
            calc=a["calc"],
            valid=a["valid"],
            known=a["known"],
            updates=len(s),
            nonzero=sum(r["actual_norm"] > 0 for r in s),
            negative_cos=sum(r["cosine"] is not None and r["cosine"] < 0 for r in s) if s else None,
            chart_harm=sum(r["c_delta"] > 0 for r in s) if s else None,
            report_harm=sum(r["x_delta"] > 0 for r in s) if s else None,
            both_decrease=sum(max(r["c_delta"], r["x_delta"]) < 0 for r in s) if s else None,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--bank", action="store_true")
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    bank, tasks, native = verify_answers(args.root)
    g = groups(bank, tasks)
    output = dict(groups=g, coverage=list(coverage(g)))
    if not args.bank:
        p, steps = verify_runs(args.root, bank, tasks, native, args.follow)
        output.update(
            summary=list(summary(p, steps)),
            steps=steps,
            dev=[x for v in p.values() for x in v],
            paired=[
                paired(p[a], p[b])
                for a, b in [
                    *((a, "START") for a in p),
                    ("MP", "S"),
                    ("MP", "M"),
                    ("MP", "SP"),
                    ("MP", "MX"),
                    ("M", "S"),
                    ("SP", "S"),
                    ("M", "MX"),
                    *(
                        [(arm, b) for arm in ("MB", "ROUTED") for b in ("S", "M", "MP", "MX")]
                        if args.follow
                        else []
                    ),
                ]
            ],
        )
    args.out.mkdir(parents=True, exist_ok=False)
    for k, v in output.items():
        table(args.out / (k + ".csv"), v)
    print(json.dumps(output["coverage"]))
    for s in "CX":
        print(s, "valid", sum(x["s"]["json_valid"] for (_, r, _), x in bank.items() if r == s))


if __name__ == "__main__":
    main()
