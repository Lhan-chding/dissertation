"""Two locked inference endpoints. No optimizer entry point."""

import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import MethodType, SimpleNamespace

import driver
import locked
import torch
from audit import assess
from mm_core import training as ops
from plan import digest, load, need, read, sha, verify
from runner import prepare_env, store
from source import route

from sr_rule_gemma_pilot import backend, oracle, preflight, step

W = Path.cwd()
OLD = Path(os.environ["PARENT"])
COMMIT = "c1b7122dfb15ee22a9499db30e33cbb681ddf95f8245f09ce1a91071597fec92"
POST = "7bc09e9d63e07c2ccb7e98992ddff47b838c9cad8e577a00d27eb2b1c70d208d"


def setup(name, action):
    need(name in ("pre", "post") and action in ("prepare", "sample", "verify"), "scope")
    root = W / name
    out = root / "pilot"
    need(root == preflight.ROOT_DIR and root / "kit" == locked.BASE, "isolation")
    lock, history = verify(root)
    old = OLD / "pilot"
    checkpoint = old / "U_B"
    proto = load(old / "protocol.json")
    need(
        sha(checkpoint / "COMMIT.json") == COMMIT
        and lock["kit"] == driver.KIT
        and preflight.digest(proto) == driver.PIN
        and backend.code_hashes() == proto["code"],
        "frozen environment",
    )
    pins = load(checkpoint / "COMMIT.json")["files"]
    need(sha(checkpoint / "UPDATE.json") == pins["UPDATE.json"], "update")
    policy = (
        proto["adapter"] if name == "pre" else load(checkpoint / "UPDATE.json")["policy_sha256"]
    )
    ledger = (old if name == "pre" else OLD / "post") / "records.jsonl"
    need(sha(ledger) == (driver.RAW if name == "pre" else POST), "parent ledger")
    targets = []
    for t in history:
        prompt = route(t["prompt"])
        targets.append(
            dict(t, prompt=prompt, old_input_id=digest(["G5", t["old_input_id"], prompt]))
        )
    task = dict(
        stage="G5",
        kit=driver.KIT,
        code=sha(W / "CODE.sha256"),
        updates=0,
        questions=[dict(key=t["key"], sha=digest(t), public=digest(t["prompt"])) for t in targets],
        n=200,
        seed=locked.SEED,
        formal=False,
    )
    if action == "prepare":
        jobs = prepare_env(Path(os.environ["V2"]), root, targets)
        need(len(jobs) == 88 and sum(j["n"] for j in jobs) == 200, "budget")
        store(root / "jobs.json", jobs)
        store(
            root / "plan.json",
            dict(task, preflight=sha(root / "logs/preflight.json"), jobs=sha(root / "jobs.json")),
        )
    need(
        load(root / "plan.json")
        == dict(task, preflight=sha(root / "logs/preflight.json"), jobs=sha(root / "jobs.json")),
        "frozen inputs",
    )
    jobs = load(root / "jobs.json")
    for t, j in zip(targets, jobs, strict=True):
        batch = t["block"] == "TRAIN"
        need(
            j
            == dict(
                **locked.public(t),
                key=t["key"],
                phase="G" if batch else "D0",
                n=8 if batch else 1,
                rng=t["group_seed"] if batch else t["seeds"][0],
            ),
            "job",
        )
    need(
        sha(W / "post_backend.py")
        == "e2693421b9abcfebf897befa04a822600269bcf453d48408f0a9eadfaca8c03d",
        "post methods",
    )
    print(name, action, "verified inputs", digest(task), policy)
    return SimpleNamespace(
        root=root,
        out=out,
        targets=targets,
        policy=policy,
        task=task,
        jobs={x["key"]: x for x in jobs},
        meta={x["key"]: x for x in targets},
        name=name,
        proto=proto,
        prior=read(ledger),
        checkpoint=checkpoint,
        pins=pins,
    )


def run(d):
    if (d.root / "done.json").exists():
        return
    e = backend.open_g0(out=d.out, model=locked.MODEL, seed=locked.SEED)
    need(e.protocol == dict(d.proto, gpu=e.protocol["gpu"]) and e.g0 == driver.G0, "model")
    e.jobs, e.meta = d.jobs, d.meta
    e.regression(read(locked.DATA / "B_scorer_check.jsonl"))
    fork = step._fork(e.model) if d.name == "post" else nullcontext()
    with fork as branch:
        if branch is not None:
            file = d.checkpoint / "state.pt"
            need(sha(file) == d.pins["state.pt"], "checkpoint sha")
            state = torch.load(file, map_location="cpu", weights_only=True)
            need(
                ops.state_hash(state) == load(d.checkpoint / "UPDATE.json")["restored_state_sha256"]
                and state["step"] == 1
                and ops.state_hash(state["reference"]) == e.adapter_hash,
                "restored state",
            )
            with torch.no_grad():
                for key, p in branch.items():
                    p.copy_(state["policy"][key])
            e.params = list(branch.values())
            e.versions = [p._version for p in e.params]
            methods = driver.post_methods()
            e.sample = MethodType(methods.sample, e)
            e.smoke = MethodType(methods.smoke, e)
        e.adapter_hash = ops.state_hash(ops.trainable_state(e.model))
        need(e.adapter_hash == d.policy, "wrong endpoint")
        protocol = dict(
            base=e.protocol,
            task=d.task,
            endpoint=d.name,
            policy=d.policy,
            reference=e.protocol["adapter"],
            parent=COMMIT,
        )
        store(d.root / "sampling.json", protocol)
        e.ident = dict(e.ident, policy_sha256=d.policy, protocol_sha256=preflight.digest(protocol))
        # The shared G4U ledger writer takes its output directory from its module.
        # Each worker has its own process and its own directory.
        driver.POST = d.out
        driver.ledger(e, d)
        need(ops.state_hash(ops.trainable_state(e.model)) == d.policy, "policy changed")
    need(ops.state_hash(ops.trainable_state(e.model)) == d.proto["adapter"], "g0 changed")


def check(d):
    proto = load(d.root / "sampling.json")
    need(
        proto
        == dict(
            base=load(d.out / "protocol.json"),
            task=d.task,
            endpoint=d.name,
            policy=d.policy,
            reference=d.proto["adapter"],
            parent=COMMIT,
        ),
        "sampling protocol",
    )
    proof = load(d.root / "logs/preflight.json")
    need(
        load(d.out / "regression.json") == proof["regression"]
        and proof["regression"]["passed"] == 182,
        "regression",
    )
    rows = read(d.out / "records.jsonl")
    fixed = set(driver.UNCHANGED) - {"prompt", "prompt_tensor_hash", "old_input_id", "model_input"}
    count = 0
    for t in d.targets:
        key = t["key"]
        path = d.out / "traces" / (key + ".pt")
        receipt = load(path.with_suffix(".json"))
        need(
            sha(path) == receipt["sha256"]
            and receipt["visual_calls"] > 0
            and receipt["processors"] == [],
            "trace",
        )
        part = load(d.out / "parts" / (key + ".json"))
        need(len(part["items"]) == d.jobs[key]["n"], "incomplete")
        for i, x in enumerate(part["items"]):
            prev = d.prior[count]
            r = x["r"]
            need(
                rows[count] == x
                and prev["key"] == x["key"] == key
                and prev["draw"] == i == x["draw"]
                and all(prev["r"][k] == r[k] for k in fixed)
                and dict(prev["r"]["model_input"], prompt=t["prompt"]) == r["model_input"]
                and r["prompt"] == t["prompt"]
                and r["old_input_id"] == t["old_input_id"]
                and r["prompt_tensor_hash"] == proof["inputs"][key]["input_tensor_hash"]
                and r["policy_sha256"] == r["adapter_identity"] == d.policy
                and r["protocol_sha256"] == preflight.digest(proto)
                and digest(x["s"]) == digest(oracle.score(t, r, i)),
                f"drift {key}/{i}",
            )
            count += 1
    need(count == len(rows) == 200, "coverage")
    result = assess("L", d.targets, rows)
    result.update(stage="G5", endpoint=d.name, updates=0)
    store(d.root / "audit.json", result)
    store(
        d.root / "done.json",
        dict(
            stage="G5",
            endpoint=d.name,
            policy=d.policy,
            answers=count,
            updates=0,
            formal=False,
            signal=result["signal"],
            audit=sha(d.root / "audit.json"),
            records=sha(d.out / "records.jsonl"),
            jobs=sorted({x["r"]["job_id"] for x in rows}),
        ),
    )
    print("verified", load(d.root / "done.json"))


if __name__ == "__main__":
    endpoint, mode = sys.argv[1:]
    data = setup(endpoint, mode)
    if mode == "sample":
        run(data)
    if mode != "prepare":
        check(data)
