"""Continue the four locked pilot arms from their exact step-8 Adam states."""

import math
import os
import sys
import time
from pathlib import Path

import bank
import locked
import replay
import torch
import train
from bank import DEV, REFERENCE, B
from loss import layout, need, project
from mm_core import training as ops
from plan import digest, load, read, sha
from runner import store
from sr_f3_ce.training import fresh_optimizer

from sr_rule_gemma_pilot import oracle, step
from sr_rule_generalization.formal import driver, optimize

ROOT = Path.cwd()
OLD = ROOT.parent / "sr_rule_gemma_explore8_20261231"
PAIRS = (("MD", "PD"), ("MX", "PX"))
CHECKS = (4, 8, 12, 16, 20, 24)


def setup(folder):
    need(Path("/projects/_hdd/varunhdd/louis-ssvc/sr_rule_gemma_repair24_20270101") == ROOT, "root")
    driver.P = B / "plan"
    driver.OLD = replay.DEV = DEV
    bank.SCALE = 0.4
    proto, inputs, jobs, arms, main = driver.manifest()
    keys = [m["input_key"] for b in arms["M50"][8:] for m in b]
    need(keys == [f"B.M50.{n:02}.{i:02}" for n in range(9, 25) for i in range(16)], "schedule")
    dev = {
        t["key"]: t
        for t in read(DEV / "kit/targets_private.jsonl")
        if t["key"].startswith("B.DEV.")
    }
    need(list(dev) == [f"B.DEV.{i:04}" for i in range(64)], "DEV order")
    for k, t in dev.items():
        inputs[k] = t
        jobs[k] = dict(**locked.public(t), key=k, phase="D0", n=1, rng=str(t["seeds"][0]))
    e = driver.engine(folder, proto, inputs, jobs)
    prev = load(DEV / "logs/preflight.json")["inputs"]
    e.proof["inputs"].update({k: prev[k] for k in dev})
    need(e.adapter_hash == REFERENCE, "original model")
    ident = dict(
        code=sha(ROOT / "RUN.sha256"),
        base=sha(B / "registration.json"),
        jobs=digest(jobs),
        reference=REFERENCE,
        steps=24,
        seed=2026120711,
    )
    return e, keys, dev, main, ident


def sample(rank):
    role = "NV"[rank]
    folder = ROOT / role
    e, keys, _, _, registration = setup(folder)
    identity = dict(registration, role=role, scale=1.0 if role == "N" else 0.4)
    driver.bind(e, "START", 0, REFERENCE, identity)
    with bank.proposal(e, role) as (hits, layers):

        def generate():
            for k in keys:
                receipt = folder / (k + ".exposure.json")
                cached = (e.traces / (k + ".pt")).exists()
                need(not cached or receipt.exists(), "unverified sampling attempt")
                part = driver.rollout(e, k)
                info = dict(
                    key=k, role=role, layers=layers, trace=load(e.traces / (k + ".json"))["sha256"]
                )
                if cached:
                    need(load(receipt) == info, "sampling receipt")
                else:
                    need(hits.get(k, 0) == layers and (role == "N" or layers > 0), "exposure count")
                    store(receipt, info)
                for x in part["items"]:
                    yield dict(x, proposal=role, value_scale=identity["scale"])

        proof = driver.ledger(folder / "answers.jsonl", generate(), 2048)
    need(ops.state_hash(ops.trainable_state(e.model)) == REFERENCE, "g0 changed")
    store(folder / "done.json", dict(identity=identity, sha=proof, layers=layers))
    print("BANK", role, proof)


def validate(e, keys, registration):
    data = {}
    hashes = {}
    quality = {}
    for mode in "NV":
        folder = ROOT / mode
        d = load(folder / "done.json")
        path = folder / "answers.jsonl"
        scale = 1.0 if mode == "N" else 0.4
        need(
            d["identity"] == dict(registration, role=mode, scale=scale) and sha(path) == d["sha"],
            "bank provenance",
        )
        hashes[mode] = d["sha"]
        answers = read(path)
        quality[mode] = sum(x["s"]["json_valid"] for x in answers)
        need(len(answers) == 2048 and quality[mode] >= 0.9 * 2048, "bank gate")
        for j, x in enumerate(answers):
            k, i = keys[j // 8], j % 8
            t, r = e.meta[k], x["r"]
            need(
                x["key"] == k
                and x["draw"] == r["group_row_index"] == i
                and r["group_size"] == 8
                and x["proposal"] == mode
                and x["value_scale"] == scale
                and r["prompt"] == e.jobs[k]["prompt"]
                and r["model_input"]["image_sha256"] == t["image_sha256"]
                and r["prompt_tensor_hash"] == e.proof["inputs"][k]["input_tensor_hash"]
                and r["policy_sha256"] == r["reference_sha256"] == REFERENCE
                and str(r["group_seed"]) == t["group_seed"]
                and str(r["draw_seed"]) == t["draw_seeds"][i]
                and r["generation_status"] == "COMPLETE"
                and not r["technical_validation_errors"]
                and digest(x["s"]) == digest(oracle.score(t, r, i)),
                "frozen rollout",
            )
            data[k, mode, i] = x
    direct = dict(C=0, X=0)
    for k in keys:
        t = e.meta[k]
        if t["variant"] != "D":
            continue
        side = t["authority"]
        for group in layout(True):
            a = [data[k, m, i]["s"] for m, i in group]
            cov = 8 * sum(x["J_train"] * x["c_strict"] for x in a) - sum(
                x["J_train"] for x in a
            ) * sum(x["c_strict"] for x in a)
            if (
                cov > 0
                and any(x["source"] == side and x["J_train"] for x in a)
                and any(
                    x["source"] in ("C", "X") and x["source"] != side and not x["J_train"]
                    for x in a
                )
            ):
                direct[side] += 1
    need(min(direct.values()) > 0, "two-sided signal")
    return data, dict(registration, bank=hashes, direct=direct, quality=quality)


def advance(e, folder, arm, n, batch, identity, initial, params, opt, sch, before, cache):
    need(9 <= n <= 24 and sch.last_epoch == n - 1 and len(batch) == 16, "cursor")
    dest = folder / f"{n:02}.pt"
    need(not dest.exists() and not dest.with_suffix(".intent").exists(), "uncommitted Adam")
    start = time.monotonic()
    model = e.model
    ps = list(params.values())
    torch.cuda.reset_peak_memory_stats()
    if n not in cache:
        with step._fork(model) as branch:
            optimize._install(branch, initial)
            cache[n] = train.measure(model, batch)
    refs = cache[n]
    pre = train.measure(model, batch)
    gc, gx, h, records = train.gradient(model, ps, batch, pre, refs, arm.startswith("P"))
    anchor = [p.detach().clone() for p in ps]
    for p, c, x in zip(ps, gc, gx, strict=True):
        p.grad = c + x
    norm = float(torch.nn.utils.clip_grad_norm_(ps, 1.0, error_if_nonfinite=True))
    store(dest.with_suffix(".intent"), dict(n=n, before=before, job=e.job))
    opt.step()
    sch.step()
    opt.zero_grad(set_to_none=True)
    info = project(ps, anchor, gc, gx, h)
    post = train.measure(model, batch)
    for r, v in zip(batch, post, strict=True):
        next(x for x in records if x["key"] == r["key"])["post"] = v.tolist()
    state = dict(
        policy=ops.trainable_state(model),
        optimizer=ops._cpu_tree(opt.state_dict()),
        scheduler=sch.state_dict(),
        n=n,
        identity=identity,
    )
    need(math.isfinite(norm) and all(bool(torch.isfinite(p).all()) for p in ps), "finite")
    with dest.open("xb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    stamp = dict(
        identity=identity,
        n=n,
        sha=sha(dest),
        before=before,
        policy=ops.state_hash(state["policy"]),
        optimizer=ops.state_hash(state["optimizer"]),
        norm=norm,
        diagnostics=info,
        pre=train.report(batch, pre, refs),
        post=train.report(batch, post, refs),
        records=records,
        job=e.job,
        seconds=time.monotonic() - start,
        peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
    )
    store(dest.with_suffix(".json"), stamp)
    print("UPDATE", arm, n, stamp["policy"], stamp["seconds"])


def evaluate(e, arm, n, policy, ident, dev, panel, main=None):
    folder = ROOT / arm / ("MAIN2" if main else f"DEV{n:02}")
    for name in ("traces", "parts"):
        (folder / name).mkdir(exist_ok=True, parents=True)
    e.out, e.traces = folder, folder / "traces"
    if main:
        driver.evaluate(e, arm, policy, main, ident)
    else:
        driver.bind(e, arm, n, policy, ident)
        answers = (driver.rollout(e, k)["items"][0] for k in dev)
        proof = driver.ledger(folder / "eval.jsonl", answers, 64)
        values = replay.probe(e.model, panel)
        need(ops.state_hash(ops.trainable_state(e.model)) == policy, "policy drift")
        store(
            folder / "done.json",
            dict(arm=arm, n=n, policy=policy, identity=ident, sha=proof, probe=values),
        )
    print("EVALUATED", arm, n, folder.name)


def run(rank):
    e, keys, dev, main, reg = setup(ROOT / f"worker{rank}")
    data, lock = validate(e, keys, reg)
    store(ROOT / f"validated{rank}.json", lock)
    initial = {k: v.clone() for k, v in ops.trainable_state(e.model).items()}
    params = {k: p for k, p in e.model.named_parameters() if p.requires_grad}
    panel = replay.tests(e)
    cache = {}
    for arm in PAIRS[rank]:
        folder = ROOT / arm
        folder.mkdir(exist_ok=True)
        pilot = OLD / arm
        d = load(pilot / "done.json")
        origin = d["identity"]
        need(
            origin["arm"] == arm
            and origin["selected"] == "V40"
            and origin["steps"] == 8
            and origin["reference"] == REFERENCE
            and origin["code"] == sha(OLD / "TRAIN.sha256")
            and d["sha"] == sha(pilot / "eval.jsonl"),
            "pilot",
        )
        identity = dict(lock, arm=arm, old=sha(pilot / "done.json"), start=d["policy"])
        optimize._install(params, initial)
        opt, sch = fresh_optimizer(e.model)
        before = REFERENCE
        for n in range(1, 9):
            old = load(pilot / f"{n:02}.json")
            need(
                old["before"] == before and old["identity"] == origin and old["n"] == n,
                "pilot chain",
            )
            before = old["policy"]
            if n in (4, 8):
                train.restore(pilot, n, e, params, opt, sch, origin)
                if n == 4:
                    evaluate(e, arm, n, before, identity, dev, panel)
        need(before == d["policy"], "pilot endpoint")
        print("RESUMED", arm, 8, before)
        for n in range(9, 25):
            path = folder / f"{n:02}.json"
            if not path.exists():
                batch = [train.prepare(e, k, data, arm) for k in keys[(n - 9) * 16 : (n - 8) * 16]]
                advance(
                    e, folder, arm, n, batch, identity, initial, params, opt, sch, before, cache
                )
            stamp = train.restore(folder, n, e, params, opt, sch, identity)
            need(stamp["before"] == before, "update chain")
            before = stamp["policy"]
            if n in CHECKS:
                evaluate(e, arm, n, before, identity, dev, panel)
        store(folder / "trained.json", dict(identity=identity, policy=before, step=24))
    for arm in PAIRS[rank]:
        folder = ROOT / arm
        done = load(folder / "trained.json")
        opt, sch = fresh_optimizer(e.model)
        stamp = train.restore(folder, 24, e, params, opt, sch, done["identity"])
        need(stamp["policy"] == done["policy"], "terminal policy")
        evaluate(e, arm, 24, done["policy"], done["identity"], dev, panel, main)


if __name__ == "__main__":
    stage, rank = sys.argv[1:]
    need(rank in ("0", "1"), "rank")
    {"bank": sample, "train": run}[stage](int(rank))
