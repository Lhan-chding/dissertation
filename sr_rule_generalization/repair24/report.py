"""CPU-only paired readout after the four trajectories finish."""

import csv
import hashlib
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path.cwd()
OLD = ROOT.parent / "sr_rule_gemma_explore8_20261231"
BASE = Path("/projects/_ssd/varunssd/louis-ssvc")
B = BASE / "sr_rule_gemma_b24_20261230"
DEV = BASE / "sr_rule_gemma_step_20261230"
ARMS = ("MD", "MX", "PD", "PX")
CONTRASTS = (("MD", "MX"), ("PD", "PX"), ("PD", "MD"), ("PX", "MX"))
STEPS = (4, 8, 12, 16, 20, 24)


def need(ok, why):
    if not ok:
        raise ValueError(why)


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def table(name, data):
    tmp = ROOT / (name + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    tmp.replace(ROOT / (name + ".csv"))


def scored(x):
    s = x["s"]
    r = x["r"]
    need(
        r["generation_status"] == "COMPLETE" and not r["technical_validation_errors"],
        "technical failure",
    )
    return (
        int(s["c_strict"]),
        int(all(s[k] == 1 for k in "SBA")),
        int(s["json_valid"]),
        int(s["c_known"]),
    )


def dev_summary(data, probe):
    need(
        len(data) == len(probe) == 64 and all(math.isfinite(x) for pair in probe for x in pair),
        "DEV",
    )
    a = np.asarray([scored(r) for r in data]).reshape(32, 2, 4)
    v = np.asarray(probe).reshape(32, 2, 2)
    c, x = v.mean(0)
    return dict(
        C=int(a[:, 0, 0].sum()),
        X=int(a[:, 1, 0].sum()),
        both=int(a[:, :, 0].prod(1).sum()),
        strict=int(a[:, :, 1].prod(1).sum()),
        invalid=int(64 - a[:, :, 2].sum()),
        unknown=int(64 - a[:, :, 3].sum()),
        bias=(c[0] + x[0]) / 2,
        gap=c[0] - x[0],
        digits_bias=(c[1] + x[1]) / 2,
        digits_gap=c[1] - x[1],
        crossing=int(((v[:, 0, 0] > 0) & (v[:, 1, 0] < 0)).sum()),
    )


def compare(a, b, strata):
    delta = np.asarray(a) - np.asarray(b)
    need(len(delta) == len(strata) == 128, "root coverage")
    rng = np.random.default_rng(2026120791)
    boot = np.zeros(10000)
    for k in sorted(set(strata)):
        group = delta[np.asarray(strata) == k]
        need(len(group) == 32, "strata")
        boot += rng.choice(group, (10000, 32)).sum(1) / 128
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return dict(
        delta_pp=100 * delta.mean(),
        lo_pp=100 * lo,
        hi_pp=100 * hi,
        better=int((delta > 0).sum()),
        worse=int((delta < 0).sum()),
    )


def main_panel(records, slots, policy, paired):
    index = {(x["key"], x["draw"]): x for x in records}
    need(len(index) == len(records) == len(slots) == 512, "MAIN2")
    byroot = defaultdict(dict)
    for s in slots:
        k = (s["key"], s["draw"])
        x = index[k]
        r = x["r"]
        proof = (
            r["prompt_tensor_hash"],
            r["model_snapshot"],
            r["sampling_parameters"],
            str(r["draw_seed"]),
            r["group_seed"],
        )
        need(
            r["policy_sha256"] == policy
            and proof == paired.setdefault(k, proof)
            and str(r["draw_seed"]) == str(s["draw_seed"]),
            "paired MAIN2",
        )
        byroot[s["stratum"], s["root_id"]][s["authority"], s["draw"]] = scored(x)
    need(len(byroot) == 128, "roots")
    values = []
    for (stratum, root), m in sorted(byroot.items()):
        a = np.asarray([[m[side, i] for i in range(2)] for side in "CX"])
        c, x = a.mean(1)
        values.append(
            dict(
                stratum=stratum,
                root=root,
                C=c[0],
                X=x[0],
                Q_ind=c[0] * x[0],
                Q_pair=float(a[:, :, 0].prod(0).mean()),
                strict=c[1] * x[1],
                invalid=int(4 - a[:, :, 2].sum()),
                unknown=int(4 - a[:, :, 3].sum()),
            )
        )
    return values


def main():
    reg = load(ROOT / "validated0.json")
    need(
        reg == load(ROOT / "validated1.json") and reg["code"] == sha(ROOT / "RUN.sha256"),
        "registration",
    )
    base = [x for x in rows(DEV / "pilot/records.jsonl") if x["key"].startswith("B.DEV.")]
    start = load(OLD / "validated0.json")["start"]
    dev = [dict(arm="START", step=0, **dev_summary(base, start))]
    slots = rows(B / "plan/eval_keys.jsonl")
    baseline = []
    for name in ("START0", "START1"):
        path = B / name / "eval.jsonl"
        d = load(path.with_name("done.json"))
        need(d["records"] == sha(path) and d["policy"] == reg["reference"], "start")
        baseline.extend(rows(path))
    paired = {}
    panels = {"START": main_panel(baseline, slots, reg["reference"], paired)}
    updates = []
    for arm in ARMS:
        folder = ROOT / arm
        trained = load(folder / "trained.json")
        identity = trained["identity"]
        need(all(identity[k] == v for k, v in reg.items()) and identity["arm"] == arm, "identity")
        policy = reg["reference"]
        for n in range(1, 25):
            path = (OLD / arm if n <= 8 else folder) / f"{n:02}.json"
            s = load(path)
            need(
                s["n"] == n
                and s["before"] == policy
                and s["identity"]["arm"] == arm
                and len(s["records"]) == 16,
                "chain",
            )
            if n > 8:
                need(
                    s["identity"] == identity
                    and load(path.with_suffix(".intent"))["before"] == policy,
                    "intent",
                )
            policy = s["policy"]
            updates.append(
                dict(
                    arm=arm,
                    n=n,
                    policy=policy,
                    optimizer=s["optimizer"],
                    seconds=s["seconds"],
                    peak=s["peak_GiB"],
                    cosine=s["diagnostics"]["cosine"],
                    projected=s["diagnostics"]["triggered"],
                    job=s["job"],
                )
            )
            if n in STEPS:
                dest = OLD / arm if n == 8 else folder / f"DEV{n:02}"
                d = load(dest / "done.json")
                p = dest / "eval.jsonl"
                need(d["sha"] == sha(p) and d["policy"] == policy, "DEV receipt")
                answers = rows(p)
                for a, b in zip(answers, base, strict=True):
                    need(
                        a["key"] == b["key"]
                        and a["r"]["policy_sha256"] == policy
                        and all(
                            a["r"][f] == b["r"][f]
                            for f in ("prompt_tensor_hash", "draw_seed", "sampling_parameters")
                        ),
                        "DEV alignment",
                    )
                dev.append(dict(arm=arm, step=n, **dev_summary(answers, d["probe"])))
        dest = folder / "MAIN2"
        d = load(dest / "done.json")
        need(
            d["policy"] == trained["policy"] == policy
            and d["records"] == sha(dest / "eval.jsonl")
            and d["identity"] == identity,
            "MAIN2 receipt",
        )
        panels[arm] = main_panel(rows(dest / "eval.jsonl"), slots, policy, paired)
    table("steps", updates)
    table("dev", dev)
    table("roots", [dict(arm=a, **r) for a, p in panels.items() for r in p])
    table(
        "main2",
        [
            dict(
                arm=a,
                **{
                    k: float(np.mean([r[k] for r in p]))
                    for k in ("C", "X", "Q_ind", "Q_pair", "strict")
                },
                invalid=sum(r["invalid"] for r in p),
                unknown=sum(r["unknown"] for r in p),
            )
            for a, p in panels.items()
        ],
    )
    differences = []
    for a, b in CONTRASTS:
        for metric in ("Q_ind", "strict", "Q_pair"):
            differences.append(
                dict(
                    arm=a,
                    vs=b,
                    metric=metric,
                    **compare(
                        [r[metric] for r in panels[a]],
                        [r[metric] for r in panels[b]],
                        [r["stratum"] for r in panels[a]],
                    ),
                )
            )
    table("contrasts", differences)
    lookup = {(r["arm"], r["step"]): r["both"] for r in dev}
    table(
        "trajectory",
        [
            dict(arm=a, vs=b, step=n, delta_pairs=lookup[a, n] - lookup[b, n])
            for a, b in CONTRASTS
            for n in STEPS
        ],
    )
    receipt = dict(
        job=os.environ["SLURM_JOB_ID"],
        arms=ARMS,
        updates=len(updates),
        registration=reg,
        primary=differences[0],
        files={p.name: sha(p) for p in sorted(ROOT.glob("*.csv"))},
    )
    tmp = ROOT / "verified.tmp"
    tmp.write_text(json.dumps(receipt, indent=2, allow_nan=False))
    tmp.replace(ROOT / "VERIFIED.json")
    print("VERIFIED", receipt)


if __name__ == "__main__":
    main()
