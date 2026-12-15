"""Two-GPU SR-RULE-FEEDBACK training, historical replay, and exact continuations."""

from __future__ import annotations

import fcntl
import importlib.util
import io
import math
import os
import time
import uuid
from functools import lru_cache
from pathlib import Path

from sr_rule_mechanism.runtime import training as tx
from sr_rule_mechanism.runtime.scorer import score_response
from sr_rule_mechanism.runtime.training_backend import Engine, require
from sr_rule_speed.train import _OrderedForwards

SEED = 2026120711
TASK = {"A": "A_TIES", "B": "B_VALUES"}
DIGESTS = (
    "policy_sha256",
    "optimizer_sha256",
    "scheduler_sha256",
    "reference_sha256",
    "rng_sha256",
)


def bit(value):
    if type(value) is int and value in (0, 1):
        return value
    if type(value) is str and value in ("0", "1"):
        return int(value)
    raise ValueError("Expected integer binary group mask")


def masked_terms(terms, kl_keep):
    """Preserve raw KL diagnostics. The zero-KL arm excludes only the KL graph."""
    if bit(kl_keep):
        return terms
    return dict(terms, loss=terms["native"] + terms["aux"], kl=terms["kl"].detach() * 0)


def calibrate_masks(sequence_loss):
    """Test both gates and the fixed denominator using the deployed FP32 loss on CPU."""
    import torch

    def run(offset, keep, kl):
        current = torch.tensor([-1.0, -1.5], requires_grad=True)
        sampler = current.detach() - offset
        reference = current.detach() + offset
        coefficient = _apply_mask([1.0, -1.0] * 4, keep)[0]
        terms = masked_terms(sequence_loss(current, sampler, reference, coefficient, 0.0), kl)
        (terms["loss"] / 128).backward()
        return float(terms["native"].detach()), float(terms["kl"].detach()), current.grad

    off_a, off_b = run(0.25, 0, 1), run(0.50, 0, 1)
    zero = run(0.50, 0, 0)
    on = run(0.50, 1, 1)
    require(
        off_a[0] == off_b[0] == zero[0] == zero[1] == 0
        and on[0] != 0
        and not zero[2].any()
        and off_a[1] > 0
        and off_b[1] == on[1]
        and not torch.equal(off_a[2], off_b[2]),
        "Policy or KL mask leaked",
    )
    expected = -torch.exp(torch.tensor(0.5)) / (128 * 2)
    require(
        torch.allclose(on[2] - off_b[2], expected, atol=1e-9, rtol=1e-6),
        "Changed unmasked sequence denominator",
    )
    return dict(
        masked_policy_zero=True, masked_kl_zero=True, retained_kl_active=True, denominator=128
    )


def update(engine, rows, advantages, kl_keep=None):
    """Native Engine.update accumulation with a group-level KL intervention and logging."""
    import torch
    from runtime_contract import check_numerics
    from sr_f5.training import numerical_audit
    from sr_f6.objective import sequence_loss

    masks = [1] * 16 if kl_keep is None else [bit(v) for v in kl_keep]
    require(
        len(masks) == 16
        and len(rows) == len(advantages) == 128
        and len({r["request_id"] for r in rows}) == 128,
        "Expected exactly 16 G8s",
    )
    policy = engine.backend.policy_sha256
    reference = engine.backend.reference_sha256
    require(
        all(r["policy_sha256"] == policy and r["reference_sha256"] == reference for r in rows),
        "Rollout and update endpoints differ",
    )
    require(
        all(
            masks[i // 8] or (a == 0 and r["authority"] == "report")
            for i, (r, a) in enumerate(zip(rows, advantages, strict=True))
        ),
        "NOXKL only applies to masked report draws",
    )
    params = list(engine.parameters.values())
    require(all(p.grad is None for p in params), "Dirty optimizer")
    before = engine.ops.trainable_state(engine.model)
    rng = engine.ops.capture_rng()
    original_mode = engine.model.training
    engine.model.eval()
    forward = _OrderedForwards(engine, rows)
    traces = []
    totals = dict.fromkeys(("loss", "native", "aux", "kl", "kl_unweighted"), 0.0)
    try:
        for index, (row, advantage) in enumerate(zip(rows, advantages, strict=True)):
            current, sampler, ref = forward(row)
            require(
                current.numel() == row["completion_token_count"] == len(row["tokens"])
                and sampler.detach().cpu().tolist() == row["sampler_logprobs"],
                "Teacher/sampler completion token alignment differs",
            )
            keep = masks[index // 8]
            terms = masked_terms(sequence_loss(current, sampler, ref, advantage, 0.0), keep)
            (terms["loss"] / 128).backward()
            values = {k: float(terms[k].detach()) for k in totals}
            for key, value in values.items():
                totals[key] += value / 128
            traces.append(
                dict(
                    row_id=row["request_id"],
                    qid=row["root_id"],
                    tokens=row["tokens"],
                    sampler_logprobs=row["sampler_logprobs"],
                    train_logprobs=current.detach().cpu().tolist(),
                    reference_logprobs=ref.detach().cpu().tolist(),
                    kl_keep=keep,
                    advantage_fp32=float(current.new_tensor(advantage)),
                    **values,
                )
            )
            del current, sampler, ref, terms
        numerics = numerical_audit(traces)
        require(
            numerics["status"] == "FINITE" and all(map(math.isfinite, totals.values())),
            "Nonfinite training numerics",
        )
        require(all(p.grad is not None for p in params), "Incomplete gradients")
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        clipped = (
            torch.stack([p.grad.detach().double().square().sum() for p in params]).sum().sqrt()
        )
        numerics.update(
            kl_unweighted=totals["kl_unweighted"],
            gradient_norm_before_clip=float(norm),
            gradient_norm_after_clip=float(clipped),
        )
        check_numerics(numerics)
        engine.ops.restore_rng(rng)
        engine.optimizer.step()
        engine.scheduler.step()
        require(
            engine.ops.state_hash(engine.ops.capture_rng()) == engine.ops.state_hash(rng),
            "Native Adam/scheduler consumed RNG",
        )
    except BaseException:
        engine.ops.restore_rng(rng)
        raise
    finally:
        engine.optimizer.zero_grad(set_to_none=True)
        engine.model.train(original_mode)
    engine.step += 1
    require(
        engine.scheduler.last_epoch == engine.step
        and len(engine.optimizer.state) == 496
        and all(float(s["step"]) == engine.step for s in engine.optimizer.state.values()),
        "Optimizer/scheduler cursor differs",
    )
    after = engine.ops.trainable_state(engine.model)
    require(
        engine.ops.finite_tree(engine.optimizer.state_dict()) and engine.ops.finite_tree(after),
        "Nonfinite Adam or policy state",
    )
    require(engine.ops.state_hash(engine.reference) == reference, "Reference changed")
    new_hash = engine.ops.state_hash(after)
    engine.runtime.identity.update(step=engine.step, policy_hash=new_hash)
    delta = math.sqrt(
        math.fsum(float((after[k].double() - v.double()).square().sum()) for k, v in before.items())
    )
    return dict(
        step=engine.step,
        policy_before_sha256=policy,
        policy_after_sha256=new_hash,
        reference_sha256=reference,
        sequence_denominator=128,
        parameter_update_norm=delta,
        optimizer_calls=1,
        scheduler_calls=1,
        backward_calls=128,
        totals=totals,
        numerics=numerics,
        traces=traces,
        kl_keep=masks,
    )


def _index(rows, key, count):
    found = {r[key]: r for r in rows}
    require(len(found) == len(rows) == count, f"Invalid {key} cardinality")
    return found


def _ordered(groups, raw, scores, summaries):
    """Bind by group and request identity; never assign credit by JSONL row index."""
    groups = sorted(groups, key=lambda g: g["slot"])
    require(
        [g["slot"] for g in groups] == list(range(16))
        and len({g["group_id"] for g in groups}) == 16,
        "Invalid batch slot keys",
    )
    ids = [rid for g in groups for rid in g["request_ids"]]
    require(
        len(ids) == len(set(ids)) == 128 and all(len(g["request_ids"]) == 8 for g in groups),
        "Invalid ordered G8 assignments",
    )
    raw = _index(raw, "request_id", 128)
    scores = _index(scores, "request_id", 128)
    summaries = _index(summaries, "group_id", 16)
    require(set(ids) == raw.keys() == scores.keys(), "RAW/SCORES request IDs differ")
    return (
        groups,
        [raw[k] for k in ids],
        [scores[k] for k in ids],
        [summaries[g["group_id"]] for g in groups],
    )


def _validate_draw(group, draw, row):
    tx.validate_raw(row)
    require(
        all(
            row[k] == group[k]
            for k in (
                "group_id",
                "root_id",
                "case_id",
                "input_id",
                "authority",
                "task",
                "parent",
                "train_seed",
                "arm",
                "step",
                "group_seed",
                "assistant_prefill",
            )
        )
        and row["model_input"] == {k: group[k] for k in ("prompt", "image_file", "image_sha256")}
        and row["draw_seed"] == group["draw_seeds"][draw]
        and row["request_id"] == group["request_ids"][draw]
        and row["group_size"] == 8
        and row["draw"] == row["group_row_index"] == draw,
        f"Draw identity differs: {row['request_id']}",
    )


def _score(row, group, bundle):
    return dict(
        score_response(
            row["full_text"], group["private_case"], row["finish_reason"], bundle=bundle
        ),
        request_id=row["request_id"],
    )


def _dir(directory, step):
    return Path(directory) / f"step-{step:03d}"


def _marker(directory, step):
    marker = tx.load_json(_dir(directory, step) / "COMMIT.json")
    require(marker["step"] == step and marker["identity"]["train_seed"] == SEED, "Wrong step/seed")
    if step:
        require(
            marker["previous_commit_sha256"] == tx.sha(_dir(directory, step - 1) / "COMMIT.json"),
            "Broken historical training chain",
        )
    return marker


def batch(directory, step, bundle):
    """Read the original training transaction and independently recompute J and advantages."""
    folder = _dir(directory, step)
    marker = _marker(directory, step)
    tx.verify_files(folder, marker)
    groups, rows, scores, summaries = _ordered(
        *(tx.read_rows(folder / (name + ".jsonl")) for name in ("CASES", "RAW", "SCORES", "GROUPS"))
    )
    for group, summary in zip(groups, summaries, strict=True):
        require(
            all(group[k] == marker["identity"][k] for k in ("task", "arm", "parent", "train_seed"))
            and group["step"] == step
            and tx.sha(Path(group["image_file"])) == group["image_sha256"],
            "Old training group or image differs",
        )
        offset = 8 * group["slot"]
        for draw in range(8):
            row, score = rows[offset + draw], scores[offset + draw]
            _validate_draw(group, draw, row)
            actual = _score(row, group, bundle)
            require(
                row["J"] == actual["J"]
                and all(
                    actual[k] == score[k] for k in ("J", "J_eval", "J_train", "c_strict", "c_known")
                ),
                "Old scoring mismatch",
            )
        computed = tx.summarize_group(group, scores[offset : offset + 8], group["arm"])
        require(
            all(
                computed[k] == summary[k]
                for k in (
                    "request_ids",
                    "input_sha256",
                    "J",
                    "advantage_nominal",
                    "advantage_effective",
                )
            ),
            "Historical G8 credit mismatch",
        )
    return groups, rows, scores, summaries


def _verify(snapshot, marker):
    require(snapshot["step"] == marker["step"], "State step differs")
    for key in DIGESTS:
        require(
            snapshot[key] == marker[key],
            f"Step {marker['step']} {key} mismatch: expected {marker[key]}, got {snapshot[key]}",
        )
    return {k: marker[k] for k in DIGESTS}


def verify_post(engine, directory, step):
    return _verify(engine.snapshot(), _marker(directory, step))


def _load(engine, path, marker):
    import torch

    require(tx.sha(path) == marker["state_sha256"], "Checkpoint bytes differ")
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(
        state["run_id"] == marker["identity"]["run_id"]
        and state["parent"] == engine.parent
        and state["train_seed"] == SEED,
        "Wrong source state",
    )
    _verify(state, marker)
    engine.load_state(state)
    require(engine.backend.policy_sha256 == marker["policy_sha256"], "Restored policy differs")


def _replay_step(engine, directory, step, bundle):
    require(engine.step == step - 1, "Replay cursor differs")
    groups, rows, _, summaries = batch(directory, step, bundle)
    # Route both historical arms through the very same keep-bit operator as new training.
    advances = []
    checks = []
    for group, summary in zip(groups, summaries, strict=True):
        keep = int(group["arm"] != "MZERO_L" or group["authority"] == "chart")
        used = _apply_mask(summary["advantage_nominal"], keep)
        require(used == summary["advantage_effective"], "Policy gate disagrees with production")
        advances.extend(used)
        checks.append(
            dict(
                group_id=group["group_id"],
                J=summary["J"],
                A_raw=summary["advantage_nominal"],
                A_used=used,
                policy_keep=keep,
                input_sha256=summary["input_sha256"],
            )
        )
    result = update(engine, rows, advances)
    post = verify_post(engine, directory, step)
    return dict(
        step=step,
        post=post,
        group_checks=checks,
        parameter_update_norm=result["parameter_update_norm"],
        commit_sha256=tx.sha(_dir(directory, step) / "COMMIT.json"),
    )


def load_checkpoint(engine, directory, step, bundle):
    """Restore the nearest genuine state and replay every missing posterior in order."""
    for anchor in range(step, -1, -1):
        path = _dir(directory, anchor) / "state.pt"
        if path.is_file():
            _load(engine, path, _marker(directory, anchor))
            break
    else:
        raise FileNotFoundError(f"BLOCKED_ASSET: {directory} no checkpoint before {step}")
    return [_replay_step(engine, directory, n, bundle) for n in range(anchor + 1, step + 1)]


def _apply_mask(advantages, keep):
    keep = bit(keep)
    require(
        len(advantages) == 8 and all(math.isfinite(x) for x in advantages), "Invalid G8 advantages"
    )
    return list(advantages) if keep else [0.0] * 8


def _old_path(task, parent, arm):
    from .common import OLD

    allowed = ("M50", "MZERO_L", "C100") + (("ALIGN", "PLACEBO") if task == "A" else ())
    require(parent in ("b0", "b1") and arm in allowed, "Unknown historical path")
    return OLD / "paths" / TASK[task] / parent / "r1" / arm


def _engine(parent, output, run_id):
    from .common import BUNDLE, RUN

    engine = Engine(BUNDLE, RUN / "resolved_bindings.json", parent, output, SEED, run_id)
    require(
        engine.runtime.torch.cuda.device_count() == 2,
        "Training and optimizer replay require two GPUs",
    )
    engine.runtime.identity.update(experiment_id="SR-RULE-FEEDBACK-20261215")
    return engine


def replay(task, parent, arm):
    """One of eight mandatory unmodified first-step production checks, never a new training arm."""
    import torch

    from .common import BUNDLE, RUN

    require(arm in ("M50", "MZERO_L"), "Unregistered replay arm")
    directory = _old_path(task, parent, arm)
    name = f"{task}_{parent}_{arm}"
    started = time.monotonic()
    engine = _engine(parent, RUN / "replay" / name, _marker(directory, 0)["identity"]["run_id"])
    from sr_f6.objective import sequence_loss

    mask_check = calibrate_masks(sequence_loss)
    load_checkpoint(engine, directory, 0, BUNDLE)
    first = _replay_step(engine, directory, 1, BUNDLE)
    resume = None
    if name == "A_b0_M50":
        # Exercise the serialized continuation boundary, including real nonempty Adam moments.
        buffer = io.BytesIO()
        torch.save(engine.snapshot(), buffer)
        direct = _replay_step(engine, directory, 2, BUNDLE)
        buffer.seek(0)
        engine.load_state(torch.load(buffer, map_location="cpu", weights_only=True))
        verify_post(engine, directory, 1)
        continued = _replay_step(engine, directory, 2, BUNDLE)
        require(direct == continued, "Interrupted and uninterrupted updates differ")
        resume = dict(step=2, identical=True, post=continued["post"])
    return dict(
        task=task,
        parent=parent,
        arm=arm,
        first=first,
        restart=resume,
        masks=mask_check,
        hardware=engine.backend.hardware,
        elapsed_seconds=time.monotonic() - started,
        updates=3 if resume else 1,
        status="EXACT",
    )


def restore(task, parent, arm, step):
    """Return a verified old checkpoint or an exact replay in the new run, never write into OLD."""
    from .common import BUNDLE, RUN

    require(type(step) is int and 0 <= step <= 24, "Invalid historical step")
    directory = _old_path(task, parent, arm)
    marker = _marker(directory, step)
    identity = marker["identity"]
    require(
        (identity["task"], identity["parent"], identity["arm"], identity["replicate"])
        == (TASK[task], parent, arm, 1),
        "Wrong historical identity",
    )
    original = _dir(directory, step) / "state.pt"
    if original.exists():
        require(tx.sha(original) == marker["state_sha256"], "Original checkpoint bytes differ")
        return original
    target = RUN / "restored" / f"{task}_{parent}_{arm}"
    target.mkdir(parents=True, exist_ok=True)
    with (target / ".writer.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        output = _dir(target, step)
        if not output.exists():
            # A single scheduled target 6/14/22 also supplies all intervening even DEV states.
            engine = _engine(parent, target, identity["run_id"])
            for anchor in range(step - 1, -1, -1):
                source = _dir(directory, anchor) / "state.pt"
                rebuilt = _dir(target, anchor) / "state.pt"
                if source.is_file():
                    _load(engine, source, _marker(directory, anchor))
                    break
                if rebuilt.is_file():
                    saved = tx.load_json(rebuilt.parent / "COMMIT.json")
                    _verify(saved, _marker(directory, anchor))
                    _load(engine, rebuilt, saved)
                    break
            else:
                raise FileNotFoundError(f"BLOCKED_ASSET: no earlier checkpoint for {directory}")
            history = []
            for n in range(anchor + 1, step + 1):
                history.append(_replay_step(engine, directory, n, BUNDLE))
                if n == step or n % 2 == 0:
                    stage = target / f".restore-{uuid.uuid4().hex}"
                    stage.mkdir()
                    tx.write_json(stage / "REPLAY.json", history)
                    tx.publish(
                        stage,
                        _dir(target, n),
                        engine,
                        identity,
                        _marker(directory, n)["previous_commit_sha256"],
                        ["REPLAY.json"],
                    )
        saved = tx.load_json(output / "COMMIT.json")
        _verify(saved, marker)
        require(
            saved["identity"] == identity and tx.sha(output / "state.pt") == saved["state_sha256"],
            "Restored checkpoint changed",
        )
        return output / "state.pt"


@lru_cache(maxsize=1)
def _reference():
    from .common import PLAN

    spec = importlib.util.spec_from_file_location("srrf_group_credit", PLAN / "tools/feedback.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summarize(group, scores):
    """Separate raw credit, the policy intervention, and KL; all G8s stay in the denominator."""
    keep, kl = bit(group["policy_keep"]), bit(group["kl_keep"])
    require(
        kl == int(not (group["arm"] == "NOXKL" and group["authority"] == "report"))
        and (kl or not keep),
        "Unexpected KL mask",
    )
    # Native function's arm-specific policy gate is deliberately disabled; slots.csv owns the gate.
    stats = tx.summarize_group(group, scores, "UNMASKED")
    conflict = group["variant"] == "D"
    require(
        group["variant"] in ("D", "E", "P") and group["planned_conflict"] == conflict,
        "Unexpected disagreement variant",
    )
    source = [s["source"] for s in scores]
    require(all((v != "equivalent") == conflict for v in source), "Ambiguous source attribution")
    auth = "C" if group["authority"] == "chart" else "X"
    audit = _reference().audit_group(
        stats["J"],
        stats["c_strict"],
        source if conflict else None,
        auth,
        keep=bool(keep),
        conflict=conflict,
    )
    raw = stats["advantage_nominal"]
    used = _apply_mask(raw, keep)
    require(tuple(used) == audit["A"] and tuple(raw) == audit["A_raw"], "G8 CPU audit disagrees")
    stats.update(
        arm=group["arm"],
        variant=group["variant"],
        policy_keep=keep,
        kl_keep=kl,
        source=source,
        c=stats["c_strict"],
        evidence_source=[s.get("evidence_source") for s in scores],
        A_raw=raw,
        A_used=used,
        advantage_effective=used,
        d_effective=audit["d_target"],
        covariance_effective=audit["d_target"] / 8,
        zeroed_authority_group=not keep,
        coefficient_transform="NATIVE" if keep else "ZERO_POLICY",
        c_mixed=0 < sum(stats["c_strict"]) < 8,
        both_sources={"C", "X"} <= set(source),
        constant_target_mixed_J=len(set(stats["c_strict"])) == 1 and stats["J_mixed"],
    )
    stats.update({k: v for k, v in audit.items() if k.startswith(("d_", "sum_", "n_"))})
    return stats


def _reuse(groups, endpoint, spec):
    """Only identical immutable on-policy batches are eligible. No cross-policy cache."""
    step = groups[0]["step"]
    if step == 1:
        arms = ["C100"] if spec["arm"] == "C_HALF" else ["M50"]
        if spec["arm"] == "I75":
            arms.append("C100")
        if spec["arm"] in ("D00", "D25", "D50", "J_X", "J_C", "J_BI"):
            arms.append("ALIGN")
    elif step == 9 and spec["arm"] in ("MID", "EARLY"):
        arms = [spec["from_arm"]]
    else:
        return {}
    hits = {}
    for arm in arms:
        pending = [g for g in groups if g["slot"] not in hits]
        if pending:
            hits.update(_reuse_arm(pending, endpoint, spec, step, arm))
    if step == 9:
        require(len(hits) == 16, "Window fork batch differs from original inputs or RNG")
    return hits


def _reuse_arm(groups, endpoint, spec, step, arm):
    directory = _old_path(spec["task"], spec["parent"], arm)
    previous = _marker(directory, step - 1)
    require(all(previous[k] == v for k, v in endpoint.items()), "Old sampling policy differs")
    folder = _dir(directory, step)
    marker = _marker(directory, step)
    for name in ("CASES.jsonl", "RAW.jsonl"):
        require(
            tx.sha(folder / name) == marker["artifact_sha256"][name], "Historical cache changed"
        )
    cases = _index(tx.read_rows(folder / "CASES.jsonl"), "slot", 16)
    draws = _index(tx.read_rows(folder / "RAW.jsonl"), "request_id", 128)
    hit = {}
    for group in groups:
        slot = group["slot"]
        source = cases[slot]
        if not all(
            group[k] == source[k]
            for k in (
                "task",
                "parent",
                "step",
                "authority",
                "root_id",
                "group_seed",
                "draw_seeds",
                "input_id",
                "image_sha256",
                "prompt",
                "assistant_prefill",
                "train_seed",
            )
        ):
            continue
        hit[slot] = []
        for i, old_id in enumerate(source["request_ids"]):
            row = draws[old_id]
            _validate_draw(source, i, row)
            require(all(row[k] == v for k, v in endpoint.items()), "Cached draw endpoint differs")
            # Preserve the physical locator. The new directory contains the same image bytes.
            image_root = str(Path(group["image_file"]).parent)
            hit[slot].append(
                dict(
                    row,
                    run_root=image_root,
                    root=image_root,
                    request_id=group["request_ids"][i],
                    group_id=group["group_id"],
                    arm=group["arm"],
                    case_id=group["case_id"],
                    model_input=dict(row["model_input"], image_file=group["image_file"]),
                    reuse=dict(
                        request_id=old_id,
                        path=str(folder / "RAW.jsonl"),
                        sha256=marker["artifact_sha256"]["RAW.jsonl"],
                    ),
                )
            )
    return hit


def _advance(engine, groups, directory, identity, previous, spec):
    import torch

    from .common import BUNDLE, RUN
    from .evaluate import classify

    step = engine.step + 1
    stage = directory / f".step-{step:03d}-{uuid.uuid4().hex}"
    cache = directory / "rollouts" / f"step-{step:03d}"
    stage.mkdir()
    cache.mkdir(parents=True, exist_ok=True)
    endpoint = dict(
        policy_sha256=engine.backend.policy_sha256, reference_sha256=engine.backend.reference_sha256
    )
    tx.write_json(
        stage / "INTENT.json",
        dict(
            identity=identity,
            step=step,
            previous_commit_sha256=previous,
            group_sha256=[tx.object_sha(g) for g in groups],
            **endpoint,
        ),
    )
    tx.write_rows(stage / "CASES.jsonl", groups)
    reuse = _reuse(groups, endpoint, spec)
    rows, scores, summaries = [], [], []
    started = time.monotonic()
    for group in groups:
        require(
            all(
                group[k] == identity[k]
                for k in ("arm", "task", "parent", "train_seed", "replicate", "run_id")
            )
            and group["step"] == step,
            "Wrong group identity",
        )
        raw = reuse.get(group["slot"]) or tx.group_raw(
            engine, group, RUN / "images", cache, endpoint
        )
        require(len(raw) == 8, "Incomplete group")
        for draw, row in enumerate(raw):
            _validate_draw(group, draw, row)
            score = _score(row, group, BUNDLE)
            score.update(
                classify(group["private_case"], row["full_text"], row["finish_reason"], score)
            )
            require(
                "reuse" not in row or row["J"] == score["J"], "Cached J differs after rescoring"
            )
            rows.append(dict(row, J=score["J"]))
            scores.append(score)
        stats = summarize(group, scores[-8:])
        stats.update(endpoint)
        stats.update(
            reused=group["slot"] in reuse,
            completion_tokens=[r["completion_token_count"] for r in raw],
        )
        summaries.append(stats)
    tx.write_rows(stage / "RAW.jsonl", rows)
    tx.write_rows(stage / "SCORES.jsonl", scores)
    sampled = time.monotonic()
    result = update(
        engine, rows, [a for s in summaries for a in s["A_used"]], [s["kl_keep"] for s in summaries]
    )
    traces = result.pop("traces")
    require(engine.step == step, "Unexpected cursor")
    for i, summary in enumerate(summaries):
        chunk = traces[8 * i : 8 * i + 8]
        actual = [r["advantage_fp32"] for r in chunk]
        require(
            actual == torch.tensor(summary["A_used"], dtype=torch.float32).tolist(),
            "FP32 credit differs",
        )
        summary.update(
            advantage_fp32=actual,
            kl=[r["kl"] for r in chunk],
            kl_unweighted=[r["kl_unweighted"] for r in chunk],
        )
    result.update(
        original_draws=128 - 8 * len(reuse),
        historical_draws=8 * len(reuse),
        sampling_seconds=sampled - started,
        update_seconds=time.monotonic() - sampled,
        hardware=engine.backend.hardware,
    )
    tx.write_rows(stage / "GROUPS.jsonl", summaries)
    tx.write_rows(stage / "TRACES.jsonl", traces)
    tx.write_json(stage / "UPDATE.json", result)
    rng = engine.ops.capture_rng()
    n = rng["numpy"]
    rng["numpy"] = (n[0], n[1].tolist(), n[2], n[3], n[4])
    with (stage / "RNG.pt").open("xb") as stream:
        torch.save(rng, stream)
        stream.flush()
        os.fsync(stream.fileno())
    artifacts = [
        "INTENT.json",
        "CASES.jsonl",
        "RAW.jsonl",
        "SCORES.jsonl",
        "GROUPS.jsonl",
        "TRACES.jsonl",
        "UPDATE.json",
        "RNG.pt",
    ]
    dest = _dir(directory, step)
    marker = tx.publish(stage, dest, engine, identity, previous, artifacts)
    tx.clean_committed_work(directory, step)
    print(
        tx.canonical(
            dict(
                event="STEP_COMMITTED",
                run_id=spec["run_id"],
                step=step,
                reused=result["historical_draws"],
                seconds=time.monotonic() - started,
            )
        ),
        flush=True,
    )
    return marker


def _origin(spec, design):
    from .common import RUN

    task, parent, arm = spec["task"], spec["parent"], spec["from_arm"]
    step = int(spec["from_step"])
    if step == 0:
        require(arm == "START" and spec["optimizer"] == "fresh", "Invalid fresh path")
        return None
    require(step in (8, 24) and spec["optimizer"] == "restore_full", "Invalid continuation")
    if arm in ("M50", "MZERO_L"):
        source = _old_path(task, parent, arm)
    else:
        require((task, arm, step) in (("A", "F62", 24), ("B", "F61", 24)), "Bad extension")
        source = RUN / "paths" / f"{task}_{parent}_{arm}"
    folder = _dir(source, step)
    marker = tx.load_json(folder / "COMMIT.json")
    ident = marker["identity"]
    require(
        (
            ident["task"],
            ident["parent"],
            ident["arm"],
            ident["train_seed"],
            ident["replicate"],
            marker["step"],
        )
        == (TASK[task], parent, arm, SEED, 1, step),
        "Wrong continuation source",
    )
    if arm in ("F62", "F61"):
        require(ident["design_freeze_sha256"] == design, "Continuation from different design")
    return folder


def segment(run_id, first, last):
    """Resume a contiguous registered segment. Only complete transactions advance the cursor."""
    from .common import RUN, records
    from .inputs import training_groups

    (spec,) = (r for r in records("runs") if r["run_id"] == run_id)
    start = int(spec["from_step"])
    require(
        int(spec["train_seed"]) == SEED
        and type(first) is type(last) is int
        and start < first <= last <= int(spec["last_step"]),
        "Outside frozen run",
    )
    freeze = RUN / "DESIGN_FREEZE.json"
    require(
        tx.sha(RUN / "training_design/manifest.json")
        == tx.load_json(freeze)["training_manifest_sha256"],
        "Training manifest changed",
    )
    design = tx.sha(freeze)
    origin = _origin(spec, design)
    previous = tx.sha(origin / "COMMIT.json") if origin else None
    identity = dict(
        task=TASK[spec["task"]],
        parent=spec["parent"],
        arm=spec["arm"],
        replicate=1,
        train_seed=SEED,
        run_id=run_id,
        from_step=start,
        from_arm=spec["from_arm"],
        origin_commit_sha256=previous,
        bindings_sha256=tx.sha(RUN / "resolved_bindings.json"),
        design_freeze_sha256=design,
    )
    directory = RUN / "paths" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".writer.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cursor, marker = start, None
        while cursor < last and _dir(directory, cursor + 1).exists():
            cursor += 1
            path = _dir(directory, cursor) / "COMMIT.json"
            marker = tx.load_json(path)
            require(
                marker["identity"] == identity
                and marker["step"] == cursor
                and marker["previous_commit_sha256"] == previous,
                "Broken training chain",
            )
            previous = tx.sha(path)
        require(cursor >= first - 1, "Missing preceding segment")
        if cursor == last:
            folder = _dir(directory, cursor)
            tx.verify_files(folder, marker)
            require(tx.sha(folder / "state.pt") == marker["state_sha256"], "Changed endpoint")
            tx.clean_committed_work(directory, cursor)
            return marker
        engine = _engine(spec["parent"], directory, run_id)
        if marker:
            _load(engine, _dir(directory, cursor) / "state.pt", marker)
            tx.clean_committed_work(directory, cursor)
        elif origin:
            _load(engine, origin / "state.pt", tx.load_json(origin / "COMMIT.json"))
        else:
            # Match the old START policy and genuinely fresh Adam/scheduler before any draws.
            old = _old_path(spec["task"], spec["parent"], "M50")
            _verify(engine.snapshot(), _marker(old, 0))
        for step in range(cursor + 1, last + 1):
            groups = training_groups(run_id, step)
            marker = _advance(engine, groups, directory, identity, previous, spec)
            previous = tx.sha(_dir(directory, step) / "COMMIT.json")
        return marker
