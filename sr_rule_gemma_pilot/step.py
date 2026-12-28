"""Single Gemma M50 transaction. The sampler, g0 adapter and historical paths stay untouched."""

from __future__ import annotations

import math
import os
import time
import uuid
from contextlib import contextmanager
from itertools import islice

import torch

from sr_rule_feedback.train import _apply_mask, calibrate_masks, masked_terms
from sr_rule_mechanism.runtime import training as tx
from sr_rule_mechanism.runtime.training_backend import require

ARMS = ("M50", "MZERO_L", "F33")


def _keys(task):
    require(task in ("A", "B"), "Unknown task")
    return [f"{task}.M50.01.{slot:02}" for slot in range(16)]


def audit_masks(task, groups, directory):
    """Compare every native draw weight against the independently shipped pilot checker."""
    from adapter.training import native_j_advantages
    from check_masks import verify
    from locked import DATA, read
    from sr_f6.objective import sequence_loss

    require([g["key"] for g in groups] == _keys(task), "Expected ordered M50 G groups only")
    for g in groups:
        require(
            [x["draw"] for x in g["items"]] == list(range(8))
            and all(x["key"] == g["key"] for x in g["items"]),
            "G8 order changed",
        )
    proof = calibrate_masks(sequence_loss)
    check_file = directory / "CHECK_MASKS.jsonl"
    verify([x for g in groups for x in g["items"]], task, check_file)
    independent = {(m["arm"], m["slot"]): m for m in read(check_file)}
    require(len(independent) == 48, "Incomplete independent mask audit")
    masks = {}
    errors = {"A_raw": 0.0, "A_used": 0.0}
    for arm in ARMS:
        for slot, row in enumerate(islice(read(DATA / f"{task}_{arm}.jsonl"), 16)):
            group = groups[slot]
            check = independent[arm, slot]
            rewards = [x["s"]["J_train"] for x in group["items"]]
            nominal = native_j_advantages(rewards)
            used = _apply_mask(nominal, row["policy_keep"])
            require(
                check["key"] == group["key"]
                and check["J_train"] == rewards
                and check["policy_keep"] == row["policy_keep"]
                and check["kl_keep"] == row["kl_keep"] == 1
                and (arm != "M50" or row["policy_keep"] == 1),
                "Frozen group or mask mismatch",
            )
            for name, vector in (("A_raw", nominal), ("A_used", used)):
                errors[name] = max(
                    errors[name], *(abs(x - y) for x, y in zip(vector, check[name], strict=True))
                )
            masks[arm, slot] = dict(
                check,
                A_raw=nominal,
                A_used=used,
                root_id=row["root_id"],
                c=[x["s"]["c_strict"] for x in group["items"]],
            )
    tx.write_rows(directory / "MASKS.jsonl", masks.values())
    tx.write_json(directory / "MASK_TEST.json", dict(proof, max_abs_error=errors))
    require(len(masks) == 48 and max(errors.values()) == 0, "G8 mask or credit differs")
    return masks


def _inputs(prompt, ids, device):
    """Teacher sees the original prompt and all completion tokens except the last target."""
    require(
        0 < len(ids) <= 1536 and all(type(i) is int and i >= 0 for i in ids), "Invalid completion"
    )
    p = {k: v.to(device) for k, v in prompt.items()}
    mask = p["attention_mask"]
    require(
        mask.ndim == 2
        and mask.size(0) == 1
        and mask.shape == p["input_ids"].shape
        and mask[0, -1] == 1
        and mask.bool().long().equal(mask)
        and bool((mask[:, 1:] >= mask[:, :-1]).all()),
        "Bad prompt padding",
    )
    require(
        {"mm_token_type_ids", "pixel_values", "image_position_ids"} <= p.keys(),
        "Missing multimodal input",
    )
    targets = p["input_ids"].new_tensor([ids])
    p["input_ids"] = torch.cat([p["input_ids"], targets[:, :-1]], dim=1)
    for field, fill in (("attention_mask", 1), ("mm_token_type_ids", 0)):
        v = p[field]
        require(v.shape == mask.shape, "Misaligned sequence field")
        p[field] = torch.cat([v, v.new_full((1, len(ids) - 1), fill)], dim=1)
    if "position_ids" in p:
        pos = p["position_ids"]
        require(pos.shape == mask.shape, "Misaligned position field")
        extra = torch.arange(1, len(ids), device=device, dtype=pos.dtype)
        p["position_ids"] = torch.cat([pos, pos[:, -1:] + extra], dim=1)
    elif not bool(mask.all()):
        p["position_ids"] = (p["attention_mask"].long().cumsum(1) - 1).masked_fill(
            ~p["attention_mask"].bool(), 0
        )
    return p, targets[0]


def _forward(model, prompt, ids, *, raw=False):
    args, targets = _inputs(prompt, ids, next(model.parameters()).device)
    logits = model(**args, use_cache=False, logits_to_keep=len(ids), return_dict=True).logits
    require(
        logits.shape[:2] == (1, len(ids)) and logits.dtype == torch.float32,
        "Gemma teacher logits shape/dtype",
    )
    if raw:
        return logits[0, -1].detach().cpu().clone()
    return logits[0].log_softmax(-1).gather(1, targets[:, None]).squeeze(1)


@contextmanager
def _fork(model):
    """Install private parameters for the fork, leaving original tensors out of Adam."""
    original = {k: p for k, p in model.named_parameters() if p.requires_grad}
    require(
        original
        and not model.training
        and all(
            (".lora_A." in k or ".lora_B." in k) and p.grad is None and p.dtype == torch.float32
            for k, p in original.items()
        ),
        "Expected clean FP32 LoRA parameters only",
    )
    owners = [
        (model.get_submodule(k.rsplit(".", 1)[0]), k.rsplit(".", 1)[1], p)
        for k, p in original.items()
    ]
    try:
        for owner, key, p in owners:
            setattr(owner, key, torch.nn.Parameter(p.detach().clone()))
        branch = {k: p for k, p in model.named_parameters() if p.requires_grad}
        require(
            original.keys() == branch.keys()
            and all(original[k].data_ptr() != p.data_ptr() for k, p in branch.items()),
            "Fork shares mutable storage",
        )
        yield branch
    finally:
        for owner, key, p in owners:
            setattr(owner, key, p)


@contextmanager
def _measure(stats, phase, device):
    gpu = device.type == "cuda"
    if gpu:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = time.monotonic()
    try:
        yield
    finally:
        if gpu:
            torch.cuda.synchronize(device)
        item = stats.setdefault(phase, dict(seconds=0.0, peak_GiB=0.0, reserved_GiB=0.0))
        item["seconds"] += time.monotonic() - start
        if gpu:
            item["peak_GiB"] = max(
                item["peak_GiB"], torch.cuda.max_memory_allocated(device) / 2**30
            )
            item["reserved_GiB"] = max(
                item["reserved_GiB"], torch.cuda.max_memory_reserved(device) / 2**30
            )


def _rows(backend, groups, masks):
    for slot, g in enumerate(groups):
        backend.check_trace(g["key"], g)
        trace = backend.trace(g["key"])
        require(len(trace["ids"]) == len(trace["logps"]) == 8, "Incomplete G trace")
        for i, item in enumerate(g["items"]):
            ids, logps = trace["ids"][i], trace["logps"][i]
            require(
                len(ids) == len(logps) == item["r"]["completion_token_count"]
                and all(map(math.isfinite, logps)),
                "Bad sampler logprob alignment",
            )
            yield dict(
                row_id=f"{g['key']}.{i}",
                qid=masks["M50", slot]["root_id"],
                tokens=ids,
                sampler_logprobs=logps,
                inputs=trace["inputs"],
                slot=slot,
                draw=i,
                finish_reason=item["r"]["finish_reason"],
            )


def _accumulate(model, params, rows, masks, stage, timers):
    from runtime_contract import check_numerics
    from sr_f5.training import numerical_audit
    from sr_f6.objective import sequence_loss

    totals = dict.fromkeys(("loss", "native", "aux", "kl", "kl_unweighted"), 0.0)
    traces = []
    device = next(model.parameters()).device
    for row in rows:
        slot, draw = row["slot"], row["draw"]
        with _measure(timers, "policy_forward", device):
            current = _forward(model, row["inputs"], row["tokens"])
            sampler = current.new_tensor(row["sampler_logprobs"])
            ref = row["ref"].to(device)
            require(sampler.tolist() == row["sampler_logprobs"], "Sampler precision changed")
            terms, audit = {}, {}
            for arm in ARMS:
                mask = masks[arm, slot]
                a = mask["A_used"][draw]
                term = masked_terms(sequence_loss(current, sampler, ref, a, 0.0), mask["kl_keep"])
                if not mask["policy_keep"]:
                    require(float(term["native"].detach()) == 0.0, "Masked policy leaked")
                if arm == "M50":
                    terms = term
                require(
                    term["kl"].requires_grad and torch.equal(term["kl"], terms["kl"]),
                    "Retained KL graph changed",
                )
                audit[arm] = dict(
                    advantage_fp32=float(current.new_tensor(a)),
                    native=float(term["native"].detach()),
                    kl=float(term["kl"].detach()),
                )
            del term
        with _measure(timers, "backward", device):
            (terms["loss"] / 128).backward()
        values = {k: float(terms[k].detach()) for k in totals}
        for k, v in values.items():
            totals[k] += v / 128
        traces.append(
            dict(
                {k: v for k, v in row.items() if k not in ("inputs", "ref")},
                train_logprobs=current.detach().tolist(),
                reference_logprobs=ref.tolist(),
                masks=audit,
                **values,
            )
        )
        del terms, current, ref, sampler
    tx.write_rows(stage / "TRACES.jsonl", traces)
    diag = numerical_audit(traces)
    require(
        len(traces) == 128
        and diag["status"] == "FINITE"
        and all(map(math.isfinite, totals.values())),
        "Incomplete or nonfinite G update",
    )
    require(all(p.grad is not None for p in params), "Incomplete LoRA gradients")
    norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
    clipped = torch.stack([p.grad.detach().double().square().sum() for p in params]).sum().sqrt()
    delta = torch.tensor(
        [
            abs(x - y)
            for t in traces
            for x, y in zip(t["train_logprobs"], t["reference_logprobs"], strict=True)
        ]
    )
    diag.update(
        kl_unweighted=totals["kl_unweighted"],
        gradient_norm_before_clip=float(norm),
        gradient_norm_after_clip=float(clipped),
        reference_max_abs=float(delta.max()),
        reference_p99_abs=float(delta.quantile(0.99)),
        reference_mean_abs=float(delta.mean()),
        denominator=128,
        backward_calls=128,
    )
    tx.write_json(stage / "NUMERICS.json", dict(numerics=diag, totals=totals))
    check_numerics(diag)
    require(diag["reference_max_abs"] == 0, "g0 teacher and frozen g0 reference disagree")
    require(float(norm) > 0, "Zero global gradient. No optimizer step attempted")


def _snapshot(identity, task, model, reference, optimizer, scheduler):
    from mm_core import training as ops
    from sr_f3_ce.training import finite_tree, validate_optimizer

    validate_optimizer(optimizer, scheduler, model=model)
    policy = ops.trainable_state(model)
    require(
        scheduler.last_epoch == 1
        and len(optimizer.state) == len(policy)
        and all(float(s["step"]) == 1 for s in optimizer.state.values()),
        "Adam or scheduler cursor differs",
    )
    rng = ops.capture_rng()
    n = rng["numpy"]
    rng["numpy"] = (n[0], n[1].tolist(), *n[2:])
    state = dict(
        identity=identity,
        task=task,
        arm="M50",
        parent="g0",
        train_seed=2026120711,
        step=1,
        parameter_names=list(policy),
        policy=policy,
        reference=reference,
        optimizer=ops._cpu_tree(optimizer.state_dict()),
        scheduler=scheduler.state_dict(),
        rng=rng,
    )
    require(finite_tree(state), "Nonfinite checkpoint")
    return state


def _probe(model, row):
    with torch.no_grad():
        value = _forward(model, row["inputs"], row["tokens"], raw=True)
        require(bool(torch.isfinite(value).all()), "Nonfinite reload probe logits")
        return value


def _reload(model, state_file, expected, probe, row):
    import numpy as np
    from mm_core import training as ops
    from sr_f3_ce.training import fresh_optimizer

    saved = torch.load(state_file, map_location="cpu", weights_only=True)
    require(ops.state_hash(saved) == expected, "Saved state changed")
    with _fork(model) as branch, torch.no_grad():
        require(list(branch) == saved["parameter_names"], "Wrong adapter order on reload")
        for k, p in branch.items():
            p.copy_(saved["policy"][k])
        opt, sch = fresh_optimizer(model)
        opt.load_state_dict(saved["optimizer"])
        sch.load_state_dict(saved["scheduler"])
        rng = dict(saved["rng"])
        n = rng["numpy"]
        rng["numpy"] = (n[0], np.asarray(n[1], dtype=np.uint32), *n[2:])
        ops.restore_rng(rng)
        restored = _snapshot(saved["identity"], saved["task"], model, saved["reference"], opt, sch)
        require(ops.state_hash(restored) == expected, "Full resume mismatch")
        actual = _probe(model, row)
        require(torch.equal(actual, probe), "Reload logits changed")
        return dict(
            probe_row=row["row_id"],
            logits_sha256=ops.state_hash(actual),
            reload_logits_max_abs=float((actual - probe).abs().max()),
            probe_position=len(row["tokens"]) - 1,
            restored_state_sha256=expected,
        )


def _transaction(backend, task, groups, stage, timers, device, rng):
    from mm_core import training as ops
    from sr_f3_ce.training import fresh_optimizer

    model, ident = backend.model, backend.identity()
    require(all(g["identity"] == ident for g in groups), "Rollout endpoint differs")
    with _measure(timers, "audit", device):
        masks = audit_masks(task, groups, stage)
        require(any(any(masks["M50", i]["A_used"]) for i in range(16)), "No mixed G group")
        rows = list(_rows(backend, groups, masks))
        reference = ops.trainable_state(model)
        ref_hash, base_hash = ops.state_hash(reference), ops.frozen_hash(model)
    with _measure(timers, "reference_forward", device), torch.no_grad():
        for row in rows:
            row["ref"] = _forward(model, row["inputs"], row["tokens"]).cpu()
    require(ops.state_hash(ops.capture_rng()) == ops.state_hash(rng), "Reference consumed RNG")
    with _fork(model) as branch:
        require(ops.state_hash(branch) == ref_hash, "Adapter fork differs from g0")
        opt, sch = fresh_optimizer(model)
        _accumulate(model, list(branch.values()), rows, masks, stage, timers)
        with _measure(timers, "optimizer", device):
            ops.restore_rng(rng)
            # This exclusive marker survives an interruption between Adam and COMMIT.
            tx.write_json(
                stage.parent / f"ADAM_{task}.json",
                dict(stage=stage.name, task=task, identity=ident, step=1),
            )
            tx.sync_directory(stage.parent)
            opt.step()
            sch.step()
            opt.zero_grad(set_to_none=True)
            require(ops.state_hash(ops.capture_rng()) == ops.state_hash(rng), "Adam consumed RNG")
        with _measure(timers, "save", device):
            state = _snapshot(ident, task, model, reference, opt, sch)
            hashes = {
                k + "_sha256": ops.state_hash(state[k])
                for k in ("policy", "reference", "optimizer", "scheduler", "rng")
            }
            require(hashes["policy_sha256"] != ref_hash, "No adapter change")
            delta = math.sqrt(
                math.fsum(
                    float((state["policy"][k].double() - v.double()).square().sum())
                    for k, v in reference.items()
                )
            )
            expected = ops.state_hash(state)
            with (stage / "state.pt").open("xb") as f:
                torch.save(state, f)
                f.flush()
                os.fsync(f.fileno())
            probe = _probe(model, rows[0])
            del opt, sch, state
    with _measure(timers, "reload", device):
        proof = _reload(model, stage / "state.pt", expected, probe, rows[0])
        require(
            ops.state_hash(ops.trainable_state(model)) == ref_hash
            and ops.frozen_hash(model) == base_hash,
            "g0 adapter or frozen weights changed",
        )
    tx.write_json(
        stage / "UPDATE.json",
        dict(
            task=task,
            arm="M50",
            step=1,
            optimizer_calls=1,
            scheduler_calls=1,
            **hashes,
            **proof,
            policy_before_sha256=ref_hash,
            parameter_update_norm=delta,
            frozen_base_sha256=base_hash,
            frozen_base_unchanged=True,
            g0_unchanged=True,
            group_receipts_sha256=tx.object_sha(groups),
        ),
    )
    return dict(
        mask_test=True,
        token_logprob_check=True,
        reference_frozen=True,
        update_finite=True,
        policy_changed=True,
        checkpoint_reload=True,
    )


def _committed(backend, task, groups, path):
    require([g["key"] for g in groups] == _keys(task), "Wrong G assignment")
    commit = tx.load_json(path / "COMMIT.json")
    require(
        commit["identity"] == backend.identity()
        and commit["task"] == task
        and commit["step"] == 1
        and commit["arm"] == "M50",
        "Changed commit identity",
    )
    files = {
        "CHECK_MASKS.jsonl",
        "MASKS.jsonl",
        "MASK_TEST.json",
        "TRACES.jsonl",
        "NUMERICS.json",
        "state.pt",
        "UPDATE.json",
        "TIMING.json",
    }
    require(
        set(commit["files"]) == files
        and all(tx.sha(path / name) == digest for name, digest in commit["files"].items()),
        "Corrupt U checkpoint or proof",
    )
    update = tx.load_json(path / "UPDATE.json")
    require(
        update["group_receipts_sha256"] == tx.object_sha(groups)
        and update["task"] == task
        and update["step"] == 1
        and update["optimizer_calls"] == 1
        and update["reload_logits_max_abs"] == 0
        and update["policy_before_sha256"] == update["reference_sha256"]
        and update["policy_sha256"] != update["reference_sha256"],
        "Invalid U evidence",
    )
    return dict(commit["checks"], commit_sha256=tx.sha(path / "COMMIT.json"))


def fork_one_step(backend, task, groups):
    _keys(task)
    dest = backend.out / f"U_{task}"
    if dest.exists():
        return _committed(backend, task, groups, dest)
    intent = backend.out / f"ADAM_{task}.json"
    if intent.exists():
        # A durable COMMIT may predate the final directory rename by one syscall.
        staged = [d for d in backend.out.glob(f".U_{task}_*") if (d / "COMMIT.json").is_file()]
        require(
            len(staged) == 1
            and not staged[0].is_symlink()
            and tx.load_json(intent)["stage"] == staged[0].name,
            "Uncommitted Adam attempt. Hold for review, never issue a second update",
        )
        checks = _committed(backend, task, groups, staged[0])
        staged[0].rename(dest)
        tx.sync_directory(backend.out)
        return checks
    from mm_core import training as ops

    stage = backend.out / f".U_{task}_{uuid.uuid4().hex}"
    stage.mkdir()
    timers = {}
    start = time.monotonic()
    rng = ops.capture_rng()
    device = next(backend.model.parameters()).device
    try:
        checks = _transaction(backend, task, groups, stage, timers, device, rng)
    finally:
        ops.restore_rng(rng)
        tx.write_json(stage / "TIMING.json", timers)
    files = {f.name: tx.sha(f) for f in stage.iterdir()}
    checks.update(
        peak_GiB=max(t["peak_GiB"] for t in timers.values()),
        u_seconds=time.monotonic() - start,
        u_path=str(dest),
    )
    tx.write_json(
        stage / "COMMIT.json",
        dict(task=task, identity=backend.identity(), step=1, arm="M50", checks=checks, files=files),
    )
    tx.sync_directory(stage)
    stage.rename(dest)
    tx.sync_directory(backend.out)
    return dict(checks, commit_sha256=tx.sha(dest / "COMMIT.json"))


def check_update(backend, task, receipt):
    groups = [tx.load_json(backend.out / "parts" / f"{k}.json") for k in _keys(task)]
    expected = _committed(backend, task, groups, backend.out / f"U_{task}")
    require(
        all(receipt["checks"].get(k) == v for k, v in expected.items()),
        "Driver receipt differs from committed U",
    )
