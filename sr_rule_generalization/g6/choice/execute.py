"""Complete only the missing g0 branch of each request. Score both against its original case."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import driver
import locked
from plan import digest, load, need, read, sha, verify
from runner import prepare_env, store

from prompts import execute, selector
from sr_rule_gemma_pilot import backend, oracle, preflight

W = Path.cwd()
OLD = Path(os.environ["PARENT"])
G5 = OLD.parent / "sr_rule_gemma_source_20261230/pre"
PINS = {"C": driver.RAW, "X": "5a9040650a38263128a9c0e7645d88793658118f20ba7afb5bef8d8496d5538f"}


def setup(side, mode):
    root = W / side
    lock, targets = verify(root)
    need(lock["kit"] == driver.KIT and root == preflight.ROOT_DIR, "kit")
    proto = load(OLD / "pilot/protocol.json")
    need(
        preflight.digest(proto) == driver.PIN and backend.code_hashes() == proto["code"],
        "policy protocol",
    )
    all_targets = [t for t in targets if ".ONLY." not in t["key"]]
    need(len(all_targets) == 80, "panel")
    queries = []
    if side == "selector":
        queries = [dict(t, prompt=selector(t["prompt"])) for t in all_targets]
    else:
        need(side in ("C", "X"), "invalid branch")
        for t in all_targets:
            label = t["prompt"].splitlines()[-1].split()[-1]
            if (label == "CHART") != (side == "C"):
                queries.append(dict(t, prompt=execute(t["prompt"], side)))
    for t in queries:
        t["old_input_id"] = digest(["G6", side, t["old_input_id"], t["prompt"]])
    if mode == "prepare":
        jobs = prepare_env(Path(os.environ["V2"]), root, queries)
        store(root / "jobs.json", jobs)
    jobs = load(root / "jobs.json")
    need(sum(j["n"] for j in jobs) == (192 if side == "selector" else 96), "budget")
    for t, j in zip(queries, jobs, strict=True):
        g = t["block"] == "TRAIN"
        need(
            dict(
                **locked.public(t),
                key=t["key"],
                phase="G" if g else "D0",
                n=8 if g else 1,
                rng=t["group_seed"] if g else t["seeds"][0],
            )
            == j,
            "request",
        )
    plan = dict(
        side=side,
        requests=len(jobs),
        jobs=sha(root / "jobs.json"),
        inputs=sha(root / "logs/preflight.json"),
        code=sha(W / "CODE.sha256"),
        targets=digest(queries),
        base=driver.PIN,
    )
    if mode == "prepare":
        store(root / "frozen.json", plan)
    need(plan == load(root / "frozen.json"), "plan drift")
    print("verified", side, plan)
    return SimpleNamespace(
        root=root,
        out=root / "pilot",
        side=side,
        targets=all_targets,
        plan=plan,
        jobs={j["key"]: j for j in jobs},
        meta={t["key"]: t for t in queries},
        proto=proto,
    )


def engine(d):
    e = backend.open_g0(out=d.out, model=locked.MODEL, seed=locked.SEED)
    need(e.g0 == driver.G0 and e.protocol == dict(d.proto, gpu=e.protocol["gpu"]), "engine")
    e.jobs, e.meta = d.jobs, d.meta
    e.regression(read(locked.DATA / "B_scorer_check.jsonl"))
    return e


def complete(d, mode):
    if mode == "sample" and not (d.root / "done.json").exists():
        e = engine(d)
        protocol = dict(base=e.protocol, request=d.plan)
        store(d.root / "sampling.json", protocol)
        e.ident = dict(e.ident, protocol_sha256=preflight.digest(protocol))
        driver.POST = d.out
        driver.ledger(e, d)
    rows = read(d.out / "records.jsonl")
    need(len(rows) == 96, "missing rows")
    seen = 0
    for k, j in d.jobs.items():
        part = load(d.out / "parts" / (k + ".json"))
        tr = d.out / "traces" / (k + ".pt")
        need(
            sha(tr) == load(tr.with_suffix(".json"))["sha256"] and len(part["items"]) == j["n"],
            "trace",
        )
        for i, x in enumerate(part["items"]):
            r = x["r"]
            need(
                rows[seen] == x
                and r["policy_sha256"] == r["reference_sha256"] == d.proto["adapter"]
                and r["prompt"] == j["prompt"]
                and digest(oracle.score(d.meta[k], r, i)) == digest(x["s"]),
                "native score",
            )
            seen += 1
    store(
        d.root / "done.json",
        dict(records=sha(d.out / "records.jsonl"), n=seen, updates=0, side=d.side),
    )
    print("complete", d.side, seen)


if __name__ == "__main__":
    name, action = sys.argv[1:]
    data = setup(name, action)
    if action in ("sample", "verify"):
        complete(data, action)
