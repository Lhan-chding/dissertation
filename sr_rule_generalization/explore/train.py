"""Six fixed eight-update arms. No proposal hook in training or evaluation."""

import math
import os
import sys
import time
from collections import Counter

import replay
import torch
from bank import DEV, REFERENCE, ROOT, engine
from loss import direction, layout, need, objective, project
from mm_core import training as ops
from plan import digest, load, read, sha
from runner import store
from selection import SCALES, choose
from sr_f3_ce.training import fresh_optimizer, validate_optimizer

from sr_rule_gemma_pilot import oracle, preflight, step
from sr_rule_generalization.formal import driver, optimize

ARMS = ("MD", "MX", "SD", "SX", "PD", "PX")


def validate(e, keys):
    selected = choose(load(ROOT / "gates.json"))
    bank = {}
    ids = {}
    for mode in "NV":
        folder = ROOT / (mode if mode == "N" else selected)
        d = load(folder / "done.json")
        path = folder / "answers.jsonl"
        ids[mode] = sha(path)
        need(
            d["g0"] == REFERENCE
            and d["sha"] == ids[mode]
            and d["identity"]["code"]
            == sha(ROOT / ("BANK.sha256" if mode == "N" else "RETRY.sha256"))
            and d["identity"]["role"] == mode
            and d["identity"]["jobs"] == digest(e.jobs),
            "bank identity",
        )
        data = read(path)
        need(len(data) == 1024 and sum(x["s"]["json_valid"] for x in data) >= 922, "bank gate")
        for pos, x in enumerate(data):
            k, i = keys[pos // 8], pos % 8
            t = e.meta[k]
            raw = x["r"]
            need(
                x["key"] == k
                and x["draw"] == raw["group_row_index"] == i
                and raw["group_size"] == 8
                and raw["generation_status"] == "COMPLETE"
                and not raw["technical_validation_errors"]
                and raw["prompt"] == e.jobs[k]["prompt"]
                and raw["model_input"]["image_sha256"] == t["image_sha256"]
                and raw["prompt_tensor_hash"] == e.proof["inputs"][k]["input_tensor_hash"]
                and raw["policy_sha256"] == raw["reference_sha256"] == REFERENCE
                and str(raw["draw_seed"]) == t["draw_seeds"][i]
                and str(raw["group_seed"]) == t["group_seed"]
                and x["proposal"] == mode
                and x["value_scale"] == (1.0 if mode == "N" else SCALES[selected])
                and digest(x["s"]) == digest(oracle.score(t, raw, i)),
                "original task or reward",
            )
            bank[k, mode, i] = x
    direct = Counter()
    for k in keys:
        t = e.meta[k]
        if t["variant"] != "D":
            continue
        for group in layout(True):
            side = t["authority"]
            data = [bank[k, m, i]["s"] for m, i in group]
            cov = 8 * sum(s["c_strict"] * s["J_train"] for s in data) - sum(
                s["c_strict"] for s in data
            ) * sum(s["J_train"] for s in data)
            if (
                cov > 0
                and any(s["source"] == side and s["J_train"] for s in data)
                and any(
                    s["source"] in ("C", "X") and s["source"] != side and not s["J_train"]
                    for s in data
                )
            ):
                direct[side] += 1
    need(min(direct["C"], direct["X"]) > 0, "direct gate")
    return bank, dict(
        bank=ids,
        selected=selected,
        retry=sha(ROOT / "RETRY.sha256"),
        reference=REFERENCE,
        code=sha(ROOT / "TRAIN.sha256"),
        steps=8,
        design=sha(ROOT / "BANK.sha256"),
        direct=dict(direct),
        kl=0.02,
    )


def prepare(e, k, bank, arm):
    src = ROOT / "N/traces" / (k + ".pt")
    need(sha(src) == load(src.with_suffix(".json"))["sha256"], "trace")
    t = torch.load(src, map_location="cpu", weights_only=True)
    h = preflight.tensor_hash(t["inputs"])
    need(t["key"] == k and h == e.proof["inputs"][k]["input_tensor_hash"], "original tensor")
    idx = {}
    slots = {
        m: [idx.setdefault(tuple(bank[k, m, i]["r"]["tokens"]), len(idx)) for i in range(8)]
        for m in "NV"
    }
    groups = [
        ([slots[m][i] for m, i in group], [bank[k, m, i]["s"]["J_train"] for m, i in group])
        for group in layout(arm[0] != "S")
    ]
    side = e.meta[k]["authority"]
    return dict(
        key=k,
        side=side,
        inputs=t["inputs"],
        input_hash=h,
        tokens=[list(t) for t in idx],
        slots=slots,
        groups=groups,
        keep=int(side == "X" or arm[1] == "D"),
    )


def scores(model, row):
    return torch.stack(
        [step._forward(model, row["inputs"], tok).double().sum() for tok in row["tokens"]]
    )


@torch.no_grad()
def measure(model, batch):
    return [scores(model, r) for r in batch]


def report(batch, values, refs):
    out = dict(C=0.0, X=0.0, bias=0.0)
    for r, v, ref in zip(batch, values, refs, strict=True):
        out[r["side"]] += float(objective(v - ref, r["groups"], r["keep"]))
        out["bias"] += float(direction(v - ref, r["slots"]))
    return out


def gradient(model, params, batch, pre, refs, restrict):
    gradients = []
    records = []
    for side in "CXH" if restrict else "CX":
        model.zero_grad(set_to_none=True)
        for r, v, ref in zip(batch, pre, refs, strict=True):
            if side != "H" and side != r["side"]:
                continue
            z = (v - ref).requires_grad_()
            loss = direction(z, r["slots"]) if side == "H" else objective(z, r["groups"], r["keep"])
            weights = torch.autograd.grad(loss, z)[0]
            need(abs(float(weights.sum())) < 1e-9 and bool(weights.isfinite().all()), "gradient")
            for tok, w, target in zip(r["tokens"], weights.tolist(), v.tolist(), strict=True):
                if w:
                    lp = step._forward(model, r["inputs"], tok).double().sum()
                    need(float(lp.detach()) == target, "likelihood replay")
                    (lp * w).backward()
            if side != "H":
                records.append(
                    dict(
                        key=r["key"],
                        side=side,
                        keep=r["keep"],
                        input_hash=r["input_hash"],
                        slots=r["slots"],
                        groups=r["groups"],
                        pre=v.tolist(),
                        ref=ref.tolist(),
                        weights=weights.tolist(),
                    )
                )
        gradients.append(
            [p.grad.detach() if p.grad is not None else torch.zeros_like(p) for p in params]
        )
    model.zero_grad(set_to_none=True)
    return gradients[0], gradients[1], gradients[2] if restrict else [], records


def restore(folder, n, e, params, opt, sch, identity):
    path = folder / f"{n:02}.pt"
    stamp = load(path.with_suffix(".json"))
    need(stamp["sha"] == sha(path) and stamp["identity"] == identity, "saved step")
    state = torch.load(path, map_location="cpu", weights_only=True)
    need(state["n"] == n and state["identity"] == identity, "step identity")
    optimize._install(params, state["policy"])
    opt.load_state_dict(state["optimizer"])
    sch.load_state_dict(state["scheduler"])
    validate_optimizer(opt, sch, model=e.model)
    need(
        sch.last_epoch == n
        and all(float(s["step"]) == n for s in opt.state.values())
        and ops.state_hash(ops.trainable_state(e.model)) == stamp["policy"]
        and ops.state_hash(ops._cpu_tree(opt.state_dict())) == stamp["optimizer"]
        and sch.state_dict() == state["scheduler"],
        "reload",
    )
    return stamp


def run(e, dev, keys, bank, lock, arm, initial, cache):
    need(arm in ARMS, "pilot only")
    folder = ROOT / arm
    folder.mkdir(exist_ok=True)
    identity = dict(lock, arm=arm)
    if (folder / "done.json").exists():
        done = load(folder / "done.json")
        need(done["identity"] == identity and done["sha"] == sha(folder / "eval.jsonl"), "old arm")
        return
    model = e.model
    params = {k: p for k, p in model.named_parameters() if p.requires_grad}
    optimize._install(params, initial)
    need(ops.state_hash(ops.trainable_state(model)) == REFERENCE, "wrong start")
    opt, sch = fresh_optimizer(model)
    ps = list(params.values())
    before = REFERENCE
    for n in range(1, 9):
        dest = folder / f"{n:02}.pt"
        if dest.with_suffix(".json").exists():
            saved = restore(folder, n, e, params, opt, sch, identity)
            need(saved["before"] == before, "chain")
            before = saved["policy"]
            continue
        need(not dest.exists() and not dest.with_suffix(".intent").exists(), "unfinished step")
        start = time.monotonic()
        batch = [prepare(e, k, bank, arm) for k in keys[(n - 1) * 16 : n * 16]]
        need(Counter(r["side"] for r in batch) == dict(C=8, X=8), "balanced batch")
        if n not in cache:
            with step._fork(model) as branch:
                optimize._install(branch, initial)
                cache[n] = [
                    {tuple(tok): v for tok, v in zip(r["tokens"], values, strict=True)}
                    for r, values in zip(batch, measure(model, batch), strict=True)
                ]
        refs = [
            torch.stack([cached[tuple(tok)] for tok in r["tokens"]])
            for r, cached in zip(batch, cache[n], strict=True)
        ]
        pre = measure(model, batch)
        need(n > 1 or all(torch.equal(a, b) for a, b in zip(pre, refs, strict=True)), "reference")
        gc, gx, h, records = gradient(model, ps, batch, pre, refs, arm.startswith("P"))
        anchor = [p.detach().clone() for p in ps]
        for p, c, x in zip(ps, gc, gx, strict=True):
            p.grad = c + x
        norm = float(torch.nn.utils.clip_grad_norm_(ps, 1.0, error_if_nonfinite=True))
        store(dest.with_suffix(".intent"), dict(before=before, n=n, job=e.job))
        opt.step()
        sch.step()
        opt.zero_grad(set_to_none=True)
        info = project(ps, anchor, gc, gx, h)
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
            pre=report(batch, pre, refs),
            post=report(batch, post, refs),
            records=records,
            job=e.job,
            seconds=time.monotonic() - start,
            peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
        )
        store(dest.with_suffix(".json"), stamp)
        restore(folder, n, e, params, opt, sch, identity)
        before = stamp["policy"]
        print(
            "STEP",
            arm,
            n,
            info["cosine"],
            info["triggered"],
            stamp["pre"],
            stamp["post"],
            stamp["seconds"],
        )
    e.out, e.traces = folder, folder / "traces"
    for name in ("traces", "parts"):
        (folder / name).mkdir(exist_ok=True)
    driver.bind(e, arm, 8, before, identity)
    answers = (driver.rollout(e, k)["items"][0] for k in dev)
    proof = driver.ledger(folder / "eval.jsonl", answers, 64)
    need(ops.state_hash(ops.trainable_state(model)) == before, "evaluation mutation")
    store(
        folder / "done.json",
        dict(
            identity=identity,
            policy=before,
            sha=proof,
            job=e.job,
            probe=replay.probe(model, replay.tests(e)),
        ),
    )
    print("DONE", arm, proof)


def main(rank):
    need(rank in (0, 1), "worker")
    replay.DEV = DEV
    e, keys, dev = engine(ROOT / f"worker{rank}")
    bank, lock = validate(e, keys)
    store(
        ROOT / f"validated{rank}.json",
        dict(lock=lock, start=replay.probe(e.model, replay.tests(e))),
    )
    initial = {k: v.clone() for k, v in ops.trainable_state(e.model).items()}
    cache = {}
    for arm in ARMS[rank::2]:
        run(e, dev, keys, bank, lock, arm, initial, cache)


if __name__ == "__main__":
    main(int(sys.argv[1]))
