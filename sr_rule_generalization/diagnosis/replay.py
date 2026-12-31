"""Local counterfactuals on the immutable M50 trajectory. No rollout or checkpoint writes."""

import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
from mm_core import training as ops
from preference import candidate, compare, evidence
from sr_f3_ce.training import fresh_optimizer
from sr_f6.objective import sequence_loss

from sr_rule_gemma_pilot import backend, step
from sr_rule_generalization.formal.optimize import _install

ROOT = Path.cwd()
B = ROOT.parent / "sr_rule_gemma_b24_20261230"
DEV = B.parent / "sr_rule_gemma_step_20261230"


def need(ok, message):
    if not ok:
        raise ValueError(message)


def read(p):
    return json.loads(p.read_text())


def rows(p):
    return [json.loads(line) for line in p.read_text().splitlines()]


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def trace(folder, key):
    f = folder / "traces" / (key + ".pt")
    need(sha(f) == read(f.with_suffix(".json"))["sha256"], "trace hash")
    t = torch.load(f, map_location="cpu", weights_only=True)
    need(t["key"] == key, "trace key")
    return t


def tests(engine):
    dev = [
        r
        for r in rows(DEV / "kit/targets_private.jsonl")
        if r["block"] == "DEV" and r["key"].startswith("B.DEV.")
    ]
    need(len(dev) == 64, "DEV count")
    out = []
    for i, r in enumerate(dev):
        key = r["key"]
        need(key == f"B.DEV.{i:04}" and r["authority"] == "CX"[i % 2], "DEV order")
        t = trace(DEV / "pilot", key)
        pair = [candidate(engine.processor.tokenizer, evidence(r, side)) for side in "CX"]
        out.append((t["inputs"], pair))
    return out


@torch.no_grad()
def probe(model, panel):
    def one(inputs, pair):
        scores = compare(lambda ids: step._forward(model, inputs, ids).tolist(), pair)
        return [scores["first"], scores["digits"]]

    return [one(*t) for t in panel]


def checkpoint(arm, n):
    folder = B / arm / "steps" / f"{n:02}"
    p = folder / "state.pt"
    update = read(folder / "UPDATE.json")
    need(sha(p) == read(folder / "COMMIT.json")["files"]["state.pt"], "state file")
    s = torch.load(p, map_location="cpu", weights_only=True)
    need(
        s["step"] == n and s["arm"] == arm and ops.state_hash(s) == update["restored_state_sha256"],
        "state mismatch",
    )
    return s


def accumulate(model, params, n, groups):
    folder = B / "M50" / "steps" / f"{n:02}"
    receipt = read(folder / "COMMIT.json")
    for f in ("UPDATE.json", "groups.jsonl", "TRACES.jsonl"):
        need(sha(folder / f) == receipt["files"][f], "formal log changed")
    saved = rows(folder / "groups.jsonl")
    traces = rows(folder / "TRACES.jsonl")
    need(len(groups) == len(saved) == 16 and len(traces) == 128, "batch")
    masks = {"full": ()}
    for i, g in enumerate(groups):
        need(g["slot"] == i and all(g[k] == v for k, v in saved[i].items()), "credits")
        if any(g["A_used"]):
            masks[f"drop{i}"] = (i,)
        if g["direct_kept"]:
            masks[f"boost{i}"] = (i,)
    for s in "CX":
        slots = tuple(g["slot"] for g in groups if g["side"] == s and any(g["A_used"]))
        if slots:
            masks[s] = slots
    buffers = {k: [torch.zeros_like(p) for p in params] for k in masks}
    for i, g in enumerate(groups):
        t = trace(B / "M50", g["input_key"])
        for j, a in enumerate(g["A_used"]):
            r = traces[i * 8 + j]
            need(
                r["row_id"] == f"{g['input_key']}.{j}"
                and t["ids"][j] == r["tokens"]
                and t["logps"][j] == r["sampler_logprobs"],
                "rollout",
            )
            cur = step._forward(model, t["inputs"], r["tokens"])
            need(cur.detach().tolist() == r["train_logprobs"], "FP32 replay drift")
            sampler = cur.new_tensor(r["sampler_logprobs"])
            ref = cur.new_tensor(r["reference_logprobs"])

            def grad(weight, retain, boost=False, cur=cur, sampler=sampler, ref=ref):
                terms = sequence_loss(cur, sampler, ref, weight, 0.0)
                objective = terms["loss"] + 3 * terms["native"] if boost else terms["loss"]
                loss = objective / 128
                return torch.autograd.grad(loss, params, retain_graph=retain)

            boosted = grad(a, True, boost=True) if g["direct_kept"] else None
            masked = grad(0.0, True) if a else None
            full = grad(a, False)
            for k, slots in masks.items():
                delta = (boosted if k.startswith("boost") else masked) if i in slots else full
                torch._foreach_add_(buffers[k], delta)
    return buffers


def replay(engine, panel, n, groups):
    model = engine.model
    u = read(B / "M50" / "steps" / f"{n:02}" / "UPDATE.json")
    prior = checkpoint("M50", n - 1) if n > 1 else None
    start = prior["policy"] if prior else ops.trainable_state(model)
    need(
        ops.state_hash(start) == u["policy_before_sha256"]
        and u["reference_sha256"] == engine.adapter_hash,
        "wrong starting policy",
    )
    panels = {}
    with step._fork(model) as params:
        _install(params, start)
        buffers = accumulate(model, list(params.values()), n, groups)
        for k, grads in buffers.items():
            _install(params, start)
            opt, sch = fresh_optimizer(model)
            if prior:
                opt.load_state_dict(copy.deepcopy(prior["optimizer"]))
                sch.load_state_dict(copy.deepcopy(prior["scheduler"]))
            need(sch.last_epoch == n - 1, "Adam cursor")
            for p, d in zip(params.values(), grads, strict=True):
                p.grad = d
            torch.nn.utils.clip_grad_norm_(list(params.values()), 1.0, error_if_nonfinite=True)
            opt.step()
            sch.step()
            opt.zero_grad(set_to_none=True)
            if k == "full":
                for field, value in [
                    ("policy", ops.trainable_state(model)),
                    ("optimizer", ops._cpu_tree(opt.state_dict())),
                    ("scheduler", sch.state_dict()),
                ]:
                    need(ops.state_hash(value) == u[field + "_sha256"], f"{field} mismatch")
                print("exact", n, u["policy_sha256"])
            panels[k] = probe(model, panel)
            print(n, k, time.time())
    return dict(step=n, policy=u["policy_sha256"], panels=panels)


def store(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(job=os.environ["SLURM_JOB_ID"], **data), allow_nan=False))
    tmp.replace(path)


def main(rank):
    need(rank in (0, 1) and torch.cuda.device_count() == 1, "worker")
    folder = ROOT / f"worker{rank}_{os.environ['SLURM_JOB_ID']}"
    folder.mkdir()
    engine = backend.Engine(folder)
    proto = read(DEV / "pilot/protocol.json")
    need(engine.protocol == dict(proto, gpu=engine.protocol["gpu"]), "protocol")
    panel = tests(engine)
    groups = [g for g in rows(ROOT / "g_train.jsonl") if g["arm"] == "M50"]
    need(len(groups) == 384 and sum(g["direct_kept"] for g in groups) == 4, "coverage")
    out = ROOT / "output"
    dest = out / ("start.json" if not rank else "single.json")
    if not dest.exists():
        with step._fork(engine.model) as params:
            if rank:
                _install(params, checkpoint("MZERO_C", 24)["policy"])
            store(
                dest,
                dict(
                    scores=probe(engine.model, panel),
                    policy=ops.state_hash(ops.trainable_state(engine.model)),
                ),
            )
    for n in range(rank + 1, 25, 2):
        path = out / f"{n:02}.json"
        if path.exists():
            continue
        print("begin", n, time.time())
        data = replay(engine, panel, n, [g for g in groups if g["step"] == n])
        store(path, data)
        print("saved", n, torch.cuda.max_memory_allocated() / 2**30, time.time())


if __name__ == "__main__":
    main(int(sys.argv[1]))
