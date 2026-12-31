"""Two fixed eight-step diagnostics using the previous immutable generation bank."""

import os
import sys
import time

import torch
from bank import ROOT, engine
from design import need
from guard import guard
from mm_core import training as ops
from objective import constrain
from plan import load, sha
from runner import store
from sr_f3_ce.training import fresh_optimizer
from train import REFERENCE, gradient, losses, measure, prepare, restore, validate

from sr_rule_gemma_pilot import step
from sr_rule_generalization.formal import driver, optimize


def main(rank):
    need(rank in (0, 1), "rank")
    arm = ("MB", "MC")[rank]
    folder = ROOT / arm
    need(not (folder / "done.json").exists(), "existing run")
    e, dev = engine(folder)
    keys = [k for k in e.meta if k.startswith("B.M50.")]
    bank, lock = validate(e, keys)
    need(
        lock == load(ROOT / "validated0.json") == load(ROOT / "validated1.json")
        and len(keys) == 128,
        "inputs",
    )
    identity = dict(lock, arm=arm, follow=sha(ROOT / "FOLLOW.sha256"))
    model = e.model
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    ps = list(params.values())
    initial = ops.trainable_state(model)
    before = ops.state_hash(initial)
    need(before == REFERENCE, "start")
    opt, sch = fresh_optimizer(model)
    for n in range(1, 9):
        dest = folder / f"{n:02}.pt"
        need(not dest.exists() and not dest.with_suffix(".intent").exists(), "step already started")
        start = time.monotonic()
        batch = [prepare(e, k, bank, True) for k in keys[(n - 1) * 16 : n * 16]]
        with step._fork(model) as branch:
            optimize._install(branch, initial)
            refs = measure(model, batch)
        pre = measure(model, batch)
        need(n > 1 or all(torch.equal(x, y) for x, y in zip(pre, refs, strict=True)), "reference")
        (gc, gx), records = gradient(model, ps, batch, pre, refs)
        anchor = [p.detach().clone() for p in ps]
        for p, c, x in zip(ps, gc, gx, strict=True):
            p.grad = c.clone() if arm == "MC" else c + x
        norm = float(torch.nn.utils.clip_grad_norm_(ps, 1.0, error_if_nonfinite=True))
        store(dest.with_suffix(".intent"), dict(before=before, n=n, job=e.job))
        opt.step()
        sch.step()
        opt.zero_grad(set_to_none=True)
        prior = losses(batch, pre, refs)
        if arm == "MB":

            def evaluate(batch=batch, refs=refs):
                v = measure(model, batch)
                return v, losses(batch, v, refs)

            info, post = guard(ps, anchor, gc, gx, prior, evaluate)
        else:
            info = constrain(ps, anchor, gc, gx, False)
            post = measure(model, batch)
        for r, v in zip(batch, post, strict=True):
            next(x for x in records if x["key"] == r["key"])["post"] = v.tolist()
        state = dict(
            policy=ops.trainable_state(model),
            optimizer=ops._cpu_tree(opt.state_dict()),
            scheduler=sch.state_dict(),
            n=n,
            identity=identity,
        )
        need(all(bool(torch.isfinite(p).all()) for p in ps), "finite")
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
            pre=prior,
            post=losses(batch, post, refs),
            records=records,
            job=e.job,
            seconds=time.monotonic() - start,
            peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
        )
        store(dest.with_suffix(".json"), stamp)
        restore(folder, n, e, params, opt, sch, identity)
        before = stamp["policy"]
        print("STEP", arm, n, info["cosine"], info.get("factor"), prior, stamp["post"])
    driver.bind(e, arm, 8, before, identity)
    answers = (driver.rollout(e, k)["items"][0] for k in dev)
    proof = driver.ledger(folder / "eval.jsonl", answers, 64)
    need(ops.state_hash(ops.trainable_state(model)) == before, "evaluation mutation")
    store(folder / "done.json", dict(identity=identity, policy=before, sha=proof, job=e.job))
    print("DONE", arm, proof)


if __name__ == "__main__":
    main(int(sys.argv[1]))
