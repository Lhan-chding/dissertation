"""Fixed two-action G6 pilot, one separate optimizer step per registered mask."""

import os

import driver
import numpy as np
import torch
from decision_stats import gate, summarize
from execute import G5, OLD, PINS, W, engine, setup
from mm_core import training as ops
from plan import digest, load, need, read, sha
from runner import store
from runtime_contract import check_numerics
from sr_f3_ce.training import fresh_optimizer
from sr_f5.training import numerical_audit
from sr_f6.objective import sequence_loss

from prompts import execute
from sr_rule_feedback.train import masked_terms
from sr_rule_gemma_pilot import oracle, preflight, step
from sr_rule_mechanism.runtime import training as tx

OUT = W / "selector"
ARMS = ("M50", "MZERO_L")


def bank(d):
    data = {}
    for side, folder in (("C", OLD), ("X", G5)):
        for counter, path in ((False, folder), (True, W / side)):
            records = path / "pilot/records.jsonl"
            pin = load(path / "done.json")["records"] if counter else PINS[side]
            need(sha(records) == pin, "ledger pin")
            for item in read(records):
                k = item["key"]
                if k not in d.meta:
                    continue
                t = d.meta[k]
                if (t["authority"] == side) == counter:
                    need(not counter, "unexpected counterfactual")
                    continue
                idx = (k, item["draw"], side)
                need(idx not in data, "duplicate")
                data[idx] = item
    need(len(data) == 384, "two complete branches")
    for t in d.targets:
        k = t["key"]
        for i in range(d.jobs[k]["n"]):
            a, b = [data[k, i, s]["r"] for s in "CX"]
            for field in set(driver.UNCHANGED) - {
                "prompt",
                "model_input",
                "old_input_id",
                "prompt_tensor_hash",
            }:
                need(a[field] == b[field], "stream " + field)
            for side in "CX":
                x = data[k, i, side]
                r = x["r"]
                seeds = t.get("draw_seeds", t.get("seeds"))
                need(
                    r["prompt"] == execute(t["prompt"], side) == r["model_input"]["prompt"]
                    and r["model_input"]["image_sha256"] == t["image_sha256"]
                    and r["policy_sha256"] == r["reference_sha256"] == d.proto["adapter"]
                    and str(r["draw_seed"]) == seeds[i]
                    and str(r["group_seed"]) == d.jobs[k]["rng"]
                    and x["g0_sha256"] == driver.G0
                    and r["generation_status"] == "COMPLETE"
                    and not r["technical_validation_errors"]
                    and digest(x["s"]) == digest(oracle.score(t, r, i)),
                    "case " + k,
                )
    return data


def make_inputs(e, d):
    tok = e.processor.tokenizer

    def ids(s):
        return tok.encode(s, add_special_tokens=False)

    prefix = '"source":"'
    head = ids(prefix)
    labels = [ids(prefix + letter) for letter in "AB"]
    need(all(x[:-1] == head for x in labels) and labels[0][-1] != labels[1][-1], "choice split")
    e.letters = [x[-1] for x in labels]
    e.prefix = head
    e.features = {}
    e.uniforms = {}
    for k, j in d.jobs.items():
        public = {f: j[f] for f in ("image", "assistant_prefill", "prompt")}
        inputs, proof = preflight.encode(e.processor, public)
        need(proof["input_tensor_hash"] == e.proof["inputs"][k]["input_tensor_hash"], "encoding")
        e.features[k] = inputs
        rng = torch.Generator(device="cpu").manual_seed(int(j["rng"]))
        n = j["n"]
        u = (
            torch.arange(n, dtype=torch.float64) + torch.rand(n, generator=rng, dtype=torch.float64)
        ) / n
        e.uniforms[k] = u[torch.randperm(n, generator=rng)].tolist()
    return dict(prefix=head, letters=e.letters, uniforms=e.uniforms)


def forward(e, k):
    args, _ = step._inputs(
        e.features[k], [*e.prefix, e.letters[0]], next(e.model.parameters()).device
    )
    logits = e.model(**args, use_cache=False, logits_to_keep=1, return_dict=True).logits[
        0, -1, e.letters
    ]
    need(logits.dtype == torch.float32 and bool(logits.isfinite().all()), "action logits")
    p = 0.25 + 0.5 * torch.sigmoid((logits[0] - logits[1]) / 4)
    return torch.stack([p, 1 - p]), logits


def fields(x, side, authority):
    s = x["s"]
    return dict(
        J=s["J_train"],
        J_eval=s["J_eval"],
        c=s["c_strict"],
        valid=s["json_valid"],
        truncated=int(x["r"]["truncated"]),
        source=s["source"],
        route=side,
        route_correct=int(side == authority),
        job=x["r"]["job_id"],
        raw_sha=digest(x),
    )


@torch.no_grad()
def measure(e, d, cache):
    rows = []
    for t in d.targets:
        k = t["key"]
        q, logits = forward(e, k)
        z = float(logits[0] - logits[1])
        p = float(q[0])
        actions = ["C" if u < p else "X" for u in e.uniforms[k]]
        options = {
            s: [fields(cache[k, i, s], s, t["authority"]) for i in range(len(actions))]
            for s in "CX"
        }
        chosen = [options[s][i] for i, s in enumerate(actions)]
        rows.append(
            dict(
                key=k,
                root=t["root_id"],
                cell=t["authority"] + t.get("variant", "D"),
                block=t["block"],
                operation=t["private_case"]["task"]["query"]["aggregate"],
                p=p,
                raw_p=float(logits.softmax(0)[0]),
                logit=z,
                logprobs=q.log().tolist(),
                actions=actions,
                chosen=chosen,
                options=options,
            )
        )
    return rows


def checked_masks(rows, cache):
    groups = [
        dict(key=r["key"], items=[cache[r["key"], i, s] for i, s in enumerate(r["actions"])])
        for r in rows
        if r["block"] == "TRAIN"
    ]
    folder = OUT / "masks"
    if not folder.exists():
        folder.mkdir()
        step.audit_masks("B", groups, folder)
    masks = {(x["arm"], x["slot"]): x for x in read(folder / "MASKS.jsonl")}
    need(
        len(masks) == 48
        and load(folder / "MASK_TEST.json")["max_abs_error"] == {"A_raw": 0, "A_used": 0},
        "masks",
    )
    for i, g in enumerate(groups):
        for arm in ARMS:
            m = masks[arm, i]
            need(
                m["J_train"] == [x["s"]["J_train"] for x in g["items"]]
                and m["kl_keep"] == 1
                and m["policy_keep"] == int(arm == "M50" or m["authority"] == "C"),
                "credit",
            )
    return masks


def accumulate(e, rows, arm, masks, params, folder):
    traces = []
    for slot, row in enumerate(x for x in rows if x["block"] == "TRAIN"):
        k = row["key"]
        mask = masks[arm, slot]
        with torch.no_grad():
            ref = forward(e, k)[0].log()
        current = forward(e, k)[0].log()
        need(torch.equal(ref, current.detach()), "reference drift")
        total = 0
        for i, action in enumerate(row["actions"]):
            j = "CX".index(action)
            chosen = current[j : j + 1]
            sampler = chosen.new_tensor([row["logprobs"][j]])
            term = masked_terms(
                sequence_loss(chosen, sampler, ref[j : j + 1], mask["A_used"][i], 0.0), 1
            )
            if not mask["policy_keep"]:
                need(float(term["native"].detach()) == 0, "policy leak")
            total = total + term["loss"] / 128
            traces.append(
                dict(
                    row_id=k + "." + str(i),
                    qid=row["root"],
                    tokens=[e.letters[j]],
                    sampler_logprobs=sampler.tolist(),
                    reference_logprobs=[float(ref[j])],
                    train_logprobs=chosen.detach().tolist(),
                    advantage=mask["A_used"][i],
                    action=action,
                )
            )
        total.backward()
    diag = numerical_audit(traces)
    need(
        len(traces) == 128
        and diag["status"] == "FINITE"
        and all(p.grad is not None for p in params),
        "gradients",
    )
    before = torch.nn.utils.clip_grad_norm_(params, 1, error_if_nonfinite=True)
    after = torch.stack([p.grad.double().square().sum() for p in params]).sum().sqrt()
    diag.update(
        gradient_norm_before_clip=float(before),
        gradient_norm_after_clip=float(after),
        kl_unweighted=diag["kl_token_max"],
        denominator=128,
        backward_calls=16,
    )
    check_numerics(diag)
    need(float(before) > 0 and diag["kl_token_max"] == 0, "zero or invalid update")
    store(folder / "numerics.json", diag)
    store(folder / "traces.json", traces)


def snapshot(identity, e, reference, opt, sch, arm):
    result = step._snapshot(identity, "B", e.model, reference, opt, sch)
    result.update(arm=arm, interface="G6_choice_only")
    return result


def branch(e, d, cache, rows, masks, arm, identity):
    folder = OUT / arm
    folder.mkdir(exist_ok=True)
    marker = folder / "ADAM.json"
    checkpoint = folder / "state.pt"
    before = ops.trainable_state(e.model)
    rng = ops.capture_rng()
    if not marker.exists():
        with step._fork(e.model) as params:
            need(ops.state_hash(params) == e.adapter_hash, "start")
            opt, sch = fresh_optimizer(e.model)
            accumulate(e, rows, arm, masks, list(params.values()), folder)
            need(ops.state_hash(ops.capture_rng()) == ops.state_hash(rng), "rng")
            tx.write_json(marker, dict(arm=arm, identity=identity, step=1))
            tx.sync_directory(folder)
            opt.step()
            sch.step()
            opt.zero_grad(set_to_none=True)
            state = snapshot(identity, e, before, opt, sch, arm)
            with checkpoint.open("xb") as f:
                torch.save(state, f)
                f.flush()
                os.fsync(f.fileno())
            with torch.no_grad():
                probe = forward(e, "B.DEV.0000")[1].tolist()
            store(
                folder / "save.json",
                dict(probe=probe, file=sha(checkpoint), state=ops.state_hash(state)),
            )
            del opt, sch, state
    need(
        load(marker) == dict(arm=arm, identity=identity, step=1)
        and (folder / "save.json").exists(),
        "uncommitted Adam attempt: never step twice",
    )
    proof = load(folder / "save.json")
    need(sha(checkpoint) == proof["file"], "file hash")
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    need(
        ops.state_hash(state) == proof["state"]
        and ops.state_hash(state["reference"]) == e.adapter_hash
        and state["arm"] == arm
        and state["step"] == 1
        and state["identity"] == identity,
        "saved identity",
    )
    with step._fork(e.model) as params, torch.no_grad():
        for key, p in params.items():
            p.copy_(state["policy"][key])
        opt, sch = fresh_optimizer(e.model)
        opt.load_state_dict(state["optimizer"])
        sch.load_state_dict(state["scheduler"])
        saved = dict(state["rng"])
        n = saved["numpy"]
        saved["numpy"] = (n[0], np.asarray(n[1], dtype=np.uint32), *n[2:])
        ops.restore_rng(saved)
        restored = snapshot(identity, e, before, opt, sch, arm)
        need(
            ops.state_hash(restored) == proof["state"]
            and forward(e, "B.DEV.0000")[1].tolist() == proof["probe"],
            "exact reload",
        )
        policy = ops.state_hash(params)
        need(policy != e.adapter_hash, "no update")
        outputs = measure(e, d, cache)
        store(folder / "panel.json", outputs)
        store(folder / "summary.json", summarize(outputs))
        store(
            folder / "COMMIT.json",
            dict(
                arm=arm,
                state=proof["state"],
                policy=policy,
                optimizer_calls=1,
                scheduler_calls=1,
                reference=e.adapter_hash,
                reload=True,
                identity=identity,
                panel=sha(folder / "panel.json"),
            ),
        )
    ops.restore_rng(rng)
    need(ops.state_hash(ops.trainable_state(e.model)) == e.adapter_hash, "g0 mutation")
    print("committed", arm, policy)


def main():
    d = setup("selector", "choice")
    cache = bank(d)
    e = engine(d)
    definition = make_inputs(e, d)
    store(OUT / "decision.json", definition)
    rows = measure(e, d, cache)
    store(OUT / "base.json", rows)
    store(OUT / "base_summary.json", summarize(rows))
    audit = gate(rows)
    store(OUT / "gate.json", audit)
    print("gate", audit["checks"])
    masks = checked_masks(rows, cache)
    identity = dict(
        experiment="G6",
        policy=e.adapter_hash,
        base=sha(OUT / "base.json"),
        decision=sha(OUT / "decision.json"),
        code=sha(W / "UPDATE.sha256"),
        plan=d.plan,
    )
    if audit["passed"]:
        base = ops.frozen_hash(e.model)
        for arm in ARMS:
            branch(e, d, cache, rows, masks, arm, identity)
        need(ops.frozen_hash(e.model) == base, "base mutation")
    store(
        OUT / "done.json",
        dict(
            identity=identity,
            gate=audit["passed"],
            updates=int(audit["passed"]) * 2,
            formal=False,
            job=e.job,
            peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
        ),
    )
    print("done", load(OUT / "done.json"))


if __name__ == "__main__":
    main()
