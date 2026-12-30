"""Online 24-step Gemma B arms. Evaluation uses the same sealed public template."""

import importlib.util
import os
import shutil
import sys
import time
from pathlib import Path
from types import MethodType

import locked
import torch
from mm_core import training as ops
from plan import G0, digest, dump, load, read, sha
from runner import store

from sr_rule_gemma_pilot import backend, oracle, preflight
from sr_rule_generalization.formal.schedule import ARMS, SAMPLING, need, schedule

W = Path.cwd()
P = W / "plan"
OLD = W.parent / "sr_rule_gemma_step_20261230"
PIN = "389f9d67959209a514213148907165b959c96d86e797cec2998257a93624ab9f"
RAW = "80123c350066d211c1afe4c634cd2000a4518c1733668c011187c742a9da8b32"
POST = "e2693421b9abcfebf897befa04a822600269bcf453d48408f0a9eadfaca8c03d"


def manifest():
    plan = load(P / "plan.json")
    need(
        plan["dual"] == "M50"
        and plan["single"] == "MZERO_C"
        and plan["step"] == 24
        and plan["g0_sha256"] == G0
        and plan["task"] == "B"
        and plan["model"] == locked.MODEL
        and str(plan["train_seed"]) == str(locked.SEED) == "2026120711"
        and not plan["legacy"],
        "scope",
    )
    need(all(sha(P / f) == v for f, v in plan["files"].items()), "plan hashes")
    index, arms, evals = schedule(
        *[read(P / (f + ".jsonl")) for f in ("targets", "train_masks", "eval_keys")]
    )
    inputs = {k: t for k, t in index.items() if t["block"] == "TRAIN"}
    inputs.update((x["key"], x) for x in evals)
    need(len(inputs) == 896, "input keys")
    proto = load(OLD / "pilot/protocol.json")
    need(
        preflight.digest(proto) == PIN
        and backend.code_hashes() == proto["code"]
        and sha(OLD / "post_backend.py") == POST,
        "registered backend",
    )
    jobs = {}
    for key, t in inputs.items():
        train = t["block"] == "TRAIN"
        jobs[key] = dict(
            **locked.public(t),
            key=key,
            phase="G" if train else "MAIN2",
            n=8 if train else 1,
            rng=str(t["group_seed"] if train else t["seeds"][0]),
        )
    return proto, inputs, jobs, arms, evals


def precheck(inputs, jobs):
    need(
        preflight.ROOT_DIR == W and preflight.SNAP.resolve() == (OLD / "snapshot").resolve(),
        "paths",
    )
    reg = oracle.regression(read(locked.DATA / "B_scorer_check.jsonl"))
    need(reg["passed"] == 182 and reg == load(OLD / "pilot/regression.json"), "scorer")
    proc = preflight.AutoProcessor.from_pretrained(preflight.SNAP, local_files_only=True)
    enc = {}
    for k, j in jobs.items():
        t = inputs[k]
        if t.get("draw") == 1:
            other = t["source_key"] + ".d0"
            if other in enc:
                need(
                    all(j[f] == jobs[other][f] for f in ("image", "prompt", "assistant_prefill")),
                    "changed draw",
                )
                enc[k] = enc[other]
                continue
        _, enc[k] = preflight.encode(
            proc, {f: j[f] for f in ("image", "prompt", "assistant_prefill")}
        )
    old = load(OLD / "logs/preflight.json")["inputs"]
    need(
        all(
            enc[f"B.M50.01.{i:02}"]["input_tensor_hash"]
            == old[f"B.M50.01.{i:02}"]["input_tensor_hash"]
            for i in range(16)
        ),
        "first-batch mismatch",
    )
    store(W / "logs/preflight.json", dict(regression=reg, inputs=enc))
    print("encoded", len(enc), "scorer", reg["passed"])


def identity():
    return dict(
        plan=sha(P / "plan.json"),
        targets=sha(P / "targets.jsonl"),
        jobs=sha(W / "logs/preflight.json"),
        code=sha(W / "CODE.sha256"),
        post=POST,
        g0=G0,
        base_protocol=PIN,
        reference=load(OLD / "pilot/protocol.json")["adapter"],
        first=RAW,
        steps=24,
        model=locked.MODEL,
        seed=locked.SEED,
        eval_sampling=SAMPLING,
    )


def pin_first(e):
    # Reuse immutable raw g0 rollouts only, never a previous optimizer or policy.
    src = OLD / "pilot"
    need(sha(src / "records.jsonl") == RAW, "g0 ledger")
    old = {(r["key"], r["draw"]): r for r in read(src / "records.jsonl")}
    e.ident = load(src / "frozen.json")["identity"]
    need(e.ident == dict(model=locked.MODEL, g0_sha256=G0, protocol_sha256=PIN), "pilot id")
    for i in range(16):
        k = f"B.M50.01.{i:02}"
        path = e.traces / (k + ".pt")
        sig = load(src / "traces" / (k + ".json"))["sha256"]
        if not path.exists():
            tmp = path.with_suffix(".copy")
            shutil.copyfile(src / "traces" / path.name, tmp)
            need(sha(tmp) == sig, "trace copy")
            os.replace(tmp, path)
        need(sha(path) == sig, "native trace")
        part = load(src / "parts" / (k + ".json"))
        need(
            part["items"] == [old[k, j] for j in range(8)] and part["identity"] == e.ident,
            "g0 part",
        )
        store(e.out / "parts" / (k + ".json"), part)


def engine(folder, proto, inputs, jobs):
    need(
        os.environ.get("SLURM_JOB_ID") and torch.cuda.device_count() == 1,
        "one allocated GPU per worker",
    )
    (folder / "parts").mkdir(parents=True, exist_ok=True)
    e = backend.Engine(folder)
    need(e.g0 == G0 and e.protocol == dict(proto, gpu=e.protocol["gpu"]), "engine protocol")
    e.jobs, e.meta = jobs, inputs
    e.regression(read(locked.DATA / "B_scorer_check.jsonl"))
    spec = importlib.util.spec_from_file_location("post_backend", OLD / "post_backend.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    e.sample = MethodType(module.Engine.sample, e)
    return e


def bind(e, arm, step, policy, registration):
    need(ops.state_hash(ops.trainable_state(e.model)) == policy, "policy drift")
    e.adapter_hash = policy
    e.versions = [p._version for p in e.params]
    if step == 0 and arm != "START":
        pin_first(e)
    else:
        e.ident = dict(
            model=locked.MODEL,
            g0_sha256=G0,
            policy_sha256=policy,
            protocol_sha256=digest([registration, arm, step, policy]),
        )


def rollout(e, key):
    file = e.out / "parts" / (key + ".json")
    t, j = e.meta[key], e.jobs[key]
    if not file.exists():
        need(t.get("step") != 1, "missing g0 cache")
        public = {f: j[f] for f in ("image", "prompt", "assistant_prefill")}
        start = time.monotonic()
        generated = e.sample(key=key, public=public, n=j["n"], rng=int(j["rng"]))
        items = [
            dict(
                key=key,
                draw=i,
                model=locked.MODEL,
                g0_sha256=G0,
                r=r,
                s=e.score(case=t, raw=r, draw=t.get("draw", i)),
            )
            for i, r in enumerate(generated)
        ]
        part = dict(key=key, identity=e.identity(), seconds=time.monotonic() - start, items=items)
    else:
        part = load(file)
    need(
        part["key"] == key and part["identity"] == e.identity() and len(part["items"]) == j["n"],
        "request identity",
    )
    for i, x in enumerate(part["items"]):
        r = x["r"]
        need(
            x["key"] == key
            and x["draw"] == i
            and x["g0_sha256"] == e.g0
            and x["model"] == locked.MODEL
            and r["prompt"] == r["model_input"]["prompt"] == j["prompt"]
            and r["model_input"]["image_sha256"] == t["image_sha256"]
            and r["policy_sha256"] == e.adapter_hash == r["adapter_identity"]
            and r["reference_sha256"] == e.protocol["adapter"]
            and r["protocol_sha256"] == e.ident["protocol_sha256"]
            and r["assistant_prefill"] == "{"
            and all(r["sampling_parameters"][k] == v for k, v in SAMPLING.items()),
            "policy/input mismatch " + key,
        )
    e.check_trace(key, part)
    store(file, part)
    return part


def ledger(path, items, n):
    tmp = path.with_suffix(".tmp")
    count = 0
    with tmp.open("w") as stream:
        for item in items:
            stream.write(dump(item) + "\n")
            count += 1
        stream.flush()
        os.fsync(stream.fileno())
    need(
        count == n and (not path.exists() or sha(tmp) == sha(path)), "ledger completeness or drift"
    )
    os.replace(tmp, path)
    return sha(path)


def train(e, arm, batches, registration):
    from sr_rule_generalization.formal.optimize import Trainer

    tr = Trainer(e, e.out, arm, registration)
    while tr.completed < 24:
        i = tr.completed
        bind(e, arm, i, tr.policy, registration)
        groups = [rollout(e, m["input_key"]) for m in batches[i]]
        need(
            ops.state_hash(ops.trainable_state(e.model)) == tr.policy, "rollout altered parameters"
        )
        tr.advance(i + 1, groups, batches[i])
        need(tr.completed == i + 1, "optimizer cursor")
        print("COMMIT", arm, tr.completed, tr.policy, time.time())

    def training_data():
        for batch in batches:
            for m in batch:
                yield from load(e.out / "parts" / (m["input_key"] + ".json"))["items"]

    proof = ledger(e.out / "train.jsonl", training_data(), 3072)
    store(
        e.out / "trained.json",
        dict(policy=tr.policy, arm=arm, step=24, ledger=proof, identity=registration),
    )
    return tr.policy


def evaluate(e, arm, policy, entries, registration):
    bind(e, arm, 0 if arm == "START" else 24, policy, registration)

    def generate():
        for x in entries:
            part = rollout(e, x["key"])
            r = part["items"][0]
            need(str(r["r"]["draw_seed"]) == x["seeds"][0], "eval seed")
            yield dict(r, key=x["source_key"], draw=x["draw"])

    proof = ledger(e.out / "eval.jsonl", generate(), len(entries))
    need(ops.state_hash(ops.trainable_state(e.model)) == policy, "eval mutation")
    store(
        e.out / "done.json",
        dict(arm=arm, policy=policy, n=len(entries), records=proof, identity=registration),
    )
    print("DONE", arm, len(entries), policy)


def main(action):
    proto, inputs, jobs, arms, evals = manifest()
    if action == "register":
        precheck(inputs, jobs)
        store(W / "registration.json", identity())
        print("locked", identity())
        return
    registration = load(W / "registration.json")
    need(registration == identity(), "registration changed")
    need(action in (*ARMS, "START0", "START1"), "scope")
    folder = W / action
    if (folder / "done.json").exists():
        need(load(folder / "done.json")["records"] == sha(folder / "eval.jsonl"), "receipt")
        return
    e = engine(folder, proto, inputs, jobs)
    if action in ARMS:
        policy = train(e, action, arms[action], registration)
        evaluate(e, action, policy, evals, registration)
    else:
        evaluate(e, "START", e.adapter_hash, evals[int(action[-1]) :: 2], registration)


if __name__ == "__main__":
    main(sys.argv[1])
