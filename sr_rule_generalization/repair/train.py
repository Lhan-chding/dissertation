"""Eight offline preference updates on original prompts. No MAIN2 or continuation path."""

import fcntl
import math
import os
import sys
import time
from collections import Counter

import torch
from bank import ROOT, B, engine
from design import direct, layout, need, proposal
from mm_core import training as ops
from objective import constrain, objective
from plan import digest, load, read, sha
from runner import store
from sr_f3_ce.training import fresh_optimizer, validate_optimizer

from sr_rule_gemma_pilot import oracle, preflight, step
from sr_rule_generalization.formal import driver, optimize

ARMS = ("S", "SP", "M", "MP", "MX")
REFERENCE = "e08c6ff170ff9564642af6b7c289581a2542783b5b066430deeed73e5da399b3"


def validate(e, keys):
    bank = {}
    ids = {}
    valid = Counter()
    for role in "CX":
        p = ROOT / role
        done = load(p / "done.json")
        path = p / "answers.jsonl"
        ids[role] = sha(path)
        need(
            ids[role] == done["sha"]
            and done["g0"] == REFERENCE
            and done["identity"]["code"] == sha(ROOT / "BANK.sha256"),
            "bank lock",
        )
        answers = read(path)
        need(len(answers) == 1024, "bank size")
        for j, x in enumerate(answers):
            k, i = keys[j // 8], j % 8
            t = e.meta[k]
            raw = x["r"]
            need(
                x["key"] == k
                and x["draw"] == i
                and raw["group_row_index"] == i
                and raw["generation_status"] == "COMPLETE"
                and not raw["technical_validation_errors"]
                and raw["policy_sha256"] == raw["reference_sha256"] == REFERENCE
                and raw["prompt"] == proposal(t["prompt"], role)
                and raw["model_input"]["image_sha256"] == t["image_sha256"]
                and str(raw["group_seed"]) == t["group_seed"]
                and str(raw["draw_seed"]) == t["draw_seeds"][i]
                and digest(oracle.score(t, raw, i)) == digest(x["s"]),
                "native rescoring",
            )
            valid[role] += x["s"]["json_valid"]
            bank[k, role, i] = x
    count = Counter()
    for k in keys:
        t = e.meta[k]
        for slots in layout(True):
            rs = [bank[k, s, i]["s"] for s, i in slots]
            if direct(t["authority"], t["variant"], rs):
                count[t["authority"]] += 1
    need(all(valid[s] >= 0.9 * 1024 and count[s] > 0 for s in "CX"), "proposal gate")
    return bank, dict(
        code=sha(ROOT / "TRAIN.sha256"),
        bank=ids,
        direct=dict(count),
        valid=dict(valid),
        reference=REFERENCE,
        design=sha(ROOT / "BANK.sha256"),
        beta=0.1,
        steps=8,
    )


def prepare(e, k, bank, mixed):
    # This tensor belongs to the original G4F prompt. Proposal prompts never enter training.
    src = B / "M50/traces" / (k + ".pt")
    need(sha(src) == load(src.with_suffix(".json"))["sha256"], "original input")
    t = torch.load(src, map_location="cpu", weights_only=True)
    h = preflight.tensor_hash(t["inputs"])
    need(t["key"] == k and h == e.proof["inputs"][k]["input_tensor_hash"], "tensor")
    idx = {}
    groups = []
    for slots in layout(mixed):
        xs = [bank[k, s, i] for s, i in slots]
        ids = []
        for x in xs:
            tok = tuple(x["r"]["tokens"])
            ids.append(idx.setdefault(tok, len(idx)))
        groups.append((ids, [x["s"]["J_train"] for x in xs]))
    return dict(
        key=k,
        side=e.meta[k]["authority"],
        inputs=t["inputs"],
        input_hash=h,
        tokens=[list(tok) for tok in idx],
        groups=groups,
    )


def scores(model, row):
    return torch.stack(
        [step._forward(model, row["inputs"], tok).double().sum() for tok in row["tokens"]]
    )


@torch.no_grad()
def measure(model, batch):
    return [scores(model, r) for r in batch]


def losses(batch, values, refs):
    result = {"C": 0.0, "X": 0.0}
    for r, v, ref in zip(batch, values, refs, strict=True):
        loss, _ = objective(v - ref, r["groups"])
        result[r["side"]] += float(loss)
    return result


def gradient(model, params, batch, values, refs):
    # Differentiate the small ranking problem first. Replay only nonzero
    # coefficients one completion at a time so no batch of graphs is retained.
    gradients = []
    records = []
    for side in "CX":
        model.zero_grad(set_to_none=True)
        for r, v, ref in zip(batch, values, refs, strict=True):
            if r["side"] != side:
                continue
            z = (v - ref).requires_grad_()
            loss, pairs = objective(z, r["groups"])
            weights = torch.autograd.grad(loss, z)[0]
            need(
                abs(float(weights.sum())) < 1e-9 and bool(weights.isfinite().all()),
                "pair gradients",
            )
            for i, w in enumerate(weights.tolist()):
                if not w:
                    continue
                logp = step._forward(model, r["inputs"], r["tokens"][i]).double().sum()
                need(float(logp.detach()) == float(v[i]), "likelihood replay")
                (w * logp).backward()
            records.append(
                dict(
                    key=r["key"],
                    side=side,
                    pairs=pairs,
                    pre=v.tolist(),
                    ref=ref.tolist(),
                    weights=weights.tolist(),
                    input_hash=r["input_hash"],
                    groups=r["groups"],
                )
            )
        gradients.append(
            [p.grad.detach() if p.grad is not None else torch.zeros_like(p) for p in params]
        )
    model.zero_grad(set_to_none=True)
    return gradients, records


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
        batch = [prepare(e, k, bank, arm.startswith("M")) for k in keys[(n - 1) * 16 : n * 16]]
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
        (gc, gx), records = gradient(model, ps, batch, pre, refs)
        anchor = [p.detach().clone() for p in ps]
        for p, c, x in zip(ps, gc, gx, strict=True):
            p.grad = x.clone() if arm == "MX" else c + x
        norm = float(torch.nn.utils.clip_grad_norm_(ps, 1.0, error_if_nonfinite=True))
        store(dest.with_suffix(".intent"), dict(before=before, n=n, job=e.job))
        opt.step()
        sch.step()
        opt.zero_grad(set_to_none=True)
        info = constrain(ps, anchor, gc, gx, arm.endswith("P"))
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
            pre=losses(batch, pre, refs),
            post=losses(batch, post, refs),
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
    store(folder / "done.json", dict(identity=identity, policy=before, sha=proof, job=e.job))
    print("DONE", arm, proof)


def main(rank):
    need(rank in (0, 1), "worker")
    e, dev = engine(ROOT / f"worker{rank}")
    keys = [k for k in e.meta if k.startswith("B.M50.")]
    need(len(keys) == 128 and e.adapter_hash == REFERENCE, "scope")
    bank, lock = validate(e, keys)
    store(ROOT / f"validated{rank}.json", lock)
    initial = {k: v.clone() for k, v in ops.trainable_state(e.model).items()}
    cache = {}
    for arm in (("S", "SP"), ("M", "MP"))[rank]:
        run(e, dev, keys, bank, lock, arm, initial, cache)
    with (ROOT / "logs/single.lock").open("a") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        run(e, dev, keys, bank, lock, "MX", initial, cache)


if __name__ == "__main__":
    main(int(sys.argv[1]))
