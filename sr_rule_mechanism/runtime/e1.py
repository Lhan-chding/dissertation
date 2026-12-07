"""One frozen two-exposure batch per anchor and six isolated one-step interventions."""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
from pathlib import Path

from .probe_cases import compact, file_sha, save_json, seed

BRANCHES = ("TRUE", "ZERO", "SHUF_0", "SHUF_1", "SHUF_2", "SHUF_3")


def read_rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream]


def branch_advantages(rows, branch, anchor_id, exposure):
    if branch not in BRANCHES or len(rows) != 128 or len({r["request_id"] for r in rows}) != 128:
        raise ValueError("An E1 branch requires a named branch and one full ordered batch")
    original, effective, groups = [], [], []
    for offset in range(0, len(rows), 8):
        group = rows[offset:offset+8]
        gid = group[0]["group_id"]
        if [r["draw"] for r in group] != list(range(8)) or any(r["group_id"] != gid for r in group):
            raise ValueError("Invalid group or draw order in E1 batch")
        rewards = [r["J"] for r in group]
        if not all(type(x) in (int, bool) and x in (0, 1) for x in rewards):
            raise ValueError("E1 requires balanced-only binary native reward")
        mean = sum(rewards) / 8
        sd = math.sqrt(sum((x - mean)**2 for x in rewards) / 8)
        a = [(x - mean) / sd for x in rewards] if sd else [0.] * 8
        perm = list(range(8))
        rng_seed = None
        if branch.startswith("SHUF_"):
            rng_seed = seed("E1_SHUFFLE", anchor_id, exposure, gid, int(branch[-1]))
            random.Random(rng_seed).shuffle(perm)
        b = [0.] * 8 if branch == "ZERO" else [a[i] for i in perm]
        changed = sum(x != y for x, y in zip(a, b, strict=True))
        groups.append(dict(group_id=gid, J=rewards, nominal=a, effective=b, permutation=perm,
                           permutation_seed=rng_seed, changed_rows=changed))
        original.extend(a)
        effective.extend(b)
    if len({g["group_id"] for g in groups}) != 16:
        raise ValueError("Duplicate G8 in E1 batch")
    return effective, dict(branch=branch, groups=groups,
                           changed_rows=sum(g["changed_rows"] for g in groups),
                           changed_groups=sum(bool(g["changed_rows"]) for g in groups))


def _historical_groups(bindings, hist_seed, arm, step):
    rows = [r for r in read_rows(bindings["legacy_groups"])
            if (r["start_seed"], r["arm"], r["step"]) == (hist_seed, arm, step)]
    rows.sort(key=lambda r: r["slot"])
    if [r["slot"] for r in rows] != list(range(16)):
        raise ValueError("Historical E1 input does not contain the 16 registered slots")
    inputs = {r["input_id"]: r for r in read_rows(bindings["legacy_inputs"])}
    cases = {r["case_id"]: r for r in read_rows(bindings["legacy_private_cases"])}
    image_root = Path(bindings["legacy_images_root"])
    result = []
    for row in rows:
        inp = inputs[row["input_id"]]
        case = cases[row["case_id"]]
        if inp["assistant_prefill"] != "{" or case["input_id"] != inp["input_id"]:
            raise ValueError("Wrong historical case/prefix mapping")
        result.append(dict(row, **{k:inp[k] for k in ("prompt","assistant_prefill","image_file")},
                           image_sha256=file_sha(image_root/inp["image_file"]),
                           authority="chart", private_case=case))
    return result, image_root


def _sample_historical_group(engine, group, root):
    """Replay actual SATDOSE scheduler routing: eight independently initialized one-row calls."""
    captures = []
    for draw, (sid, rid) in enumerate(zip(group["draw_seeds"], group["request_ids"], strict=True)):
        request = dict(group, request_id=rid)
        with engine.backend.native.independent_draw_rng(engine.runtime.torch,[sid]):
            raw = engine.sample(request,root,sid)
        if (raw["group_size"], raw["group_row_index"], raw["group_seed"], raw["seed"]) != (1,0,sid,sid):
            raise ValueError("Historical single-draw sampler routing changed")
        captures.append(dict(raw, draw=draw, draw_seed=sid, group_id=group["group_id"],
                             root_id=group["root_id"], input_id=group["input_id"],
                             case_id=group["case_id"], authority="chart"))
    return captures


def _historical_raw(bundle, hist_seed, arm):
    hist = json.loads((bundle / "config/historical_bindings.json").read_text())
    ref, = (ref for ref in hist["e1_original_step1_raw"]
            if ref["start_seed"] == hist_seed and ref["arm"] == arm)
    path = bundle / ref["bundle_path"]
    if file_sha(path) != ref["sha256"]:
        raise ValueError("Historical batch contents differ from fixed RAW binding")
    rows = read_rows(path)
    for row in rows:
        if row["policy_sha256"] != ref["policy_sha256"] or row["reference_sha256"] != ref["reference_sha256"]:
            raise ValueError("Historical trajectory carries a foreign endpoint")
        root = bundle / "reference/e1_assets"
        if file_sha(root/row["model_input"]["image_file"]) != row["model_input"]["image_sha256"]:
            raise ValueError("Historical image bytes differ")
        row["run_root"] = str(root)
    return rows


def collect_batch(engine, spec, bundle, run, bindings, directory):
    from .data import training_groups
    from .scorer import score_response

    exposure, anchor = spec["exposure"], spec["anchor"]
    legacy = anchor["mode"] == "HISTORICAL_SATDOSE"
    step = anchor["step"] + 1
    if exposure not in (0,75) or step not in (1,9):
        raise ValueError("Unknown registered E1 exposure or state")
    arm = ("T0" if exposure == 0 else "T1") if legacy else ("ALIGN" if exposure == 0 else "C100")
    if legacy and step == 1 and not bindings.get("regenerate_all_e1_start_batches", False):
        rows = _historical_raw(bundle, anchor["seed"], arm)
        source = "historical_rollout_replay"
    elif not legacy and step == 1:
        step_dir = run / "paths" / "A_TIES" / anchor["parent"] / "r1" / arm / "step-001"
        commit = json.loads((step_dir / "COMMIT.json").read_text())
        for filename in ("RAW.jsonl", "SCORES.jsonl"):
            if file_sha(step_dir / filename) != commit["artifact_sha256"][filename]:
                raise ValueError("New START batch differs from its training transaction")
        rows = read_rows(step_dir / "RAW.jsonl")
        scores = read_rows(step_dir / "SCORES.jsonl")
        for row, score in zip(rows, scores, strict=True):
            if row["request_id"] != score["request_id"]:
                raise ValueError("New START reward does not match trajectory")
            row["J"] = score["J"]
        source = "new_campaign_cache"
    else:
        if legacy:
            groups, inputs_root = _historical_groups(bindings, anchor["seed"], arm, step)
            from sr_f6.measurement import score_response as native_score
        else:
            inputs_root = run/"images"
            groups = training_groups(bundle, inputs_root, "A_TIES", anchor["parent"], 1, arm, step)
        rows = []
        policy = engine.backend.policy_sha256
        for g in groups:
            # A completed G8 can be reused unchanged after wall-time expiration.
            # A partial G8 is regenerated from its fixed seed schedule.
            cache = directory / "groups" / f'g{g["slot"]:02d}.json'
            identity = dict(policy=policy,reference=engine.backend.reference_sha256,
                            input=g["input_id"],case=g["case_id"],ids=g["request_ids"],
                            group_seed=g["group_seed"],draw_seeds=g["draw_seeds"],
                            anchor=anchor,exposure=exposure)
            if cache.is_file():
                record = json.loads(cache.read_text())
                if record["identity"] != identity:
                    raise ValueError("Cached E1 trajectory group belongs to a different stream")
                rows.extend(record["rows"])
                continue
            captures = (_sample_historical_group(engine, g, inputs_root) if legacy
                        else engine.sample_group(g, inputs_root))
            group_rows = []
            for raw in captures:
                if raw["generation_status"] != "COMPLETE" or raw["technical_validation_errors"]:
                    raise ValueError("E1 sampling returned an incomplete trajectory")
                if legacy:
                    task = g["private_case"]["task"]
                    score = native_score(raw["full_text"], task["world"], task["query"],
                                         finished=raw["finish_reason"] == "balanced",
                                         finish_reason=raw["finish_reason"])
                else:
                    score = score_response(raw["full_text"], g["private_case"], raw["finish_reason"], bundle=bundle)
                group_rows.append(dict(raw, J=score["J"], native_score=score, run_root=str(inputs_root)))
            save_json(cache,dict(identity=identity,rows=group_rows))
            rows.extend(group_rows)
        source = "regenerated_rollout_local_intervention" if step == 1 else "midpoint_on_policy"
    before = engine.backend.policy_sha256
    for row in rows:
        if (row["policy_sha256"] != before or row["reference_sha256"] != engine.backend.reference_sha256
                or len(row["tokens"]) != len(row["sampler_logprobs"])
                or len(row["tokens"]) != row["completion_token_count"] or not row["tokens"]
                or not all(map(math.isfinite,row["sampler_logprobs"]))):
            raise ValueError("E1 batch contains a foreign/incomplete trajectory")
    branch_advantages(rows, "TRUE", anchor["id"], exposure)
    tokens_sha = hashlib.sha256(compact([r["tokens"] for r in rows]).encode()).hexdigest()
    logp_sha = hashlib.sha256(compact([r["sampler_logprobs"] for r in rows]).encode()).hexdigest()
    output = directory / "RAW.jsonl"
    with tempfile.NamedTemporaryFile("w", dir=directory, delete=False) as stream:
        for row in rows:
            stream.write(compact(row) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, output)
    return dict(anchor=anchor, exposure=exposure, rollout_source=source, rows=128, policy_sha256=before,
                raw_path=str(output), raw_sha256=file_sha(output), tokens_sha256=tokens_sha,
                sampler_logprobs_sha256=logp_sha, reference_sha256=engine.backend.reference_sha256)


def retire_batch_group_cache(directory, receipt):
    """The verified aggregate contains all draw records copied from the staging groups."""
    directory = Path(directory)
    cache = directory / "groups"
    if not cache.is_dir():
        return
    aggregate = directory / "RAW.jsonl"
    if (receipt.get("status") != "COMPLETE" or receipt.get("rows") != 128
            or Path(receipt["raw_path"]) != aggregate or file_sha(aggregate) != receipt["raw_sha256"]):
        raise ValueError("Cannot retire E1 group cache before the full batch is published")
    rows = read_rows(aggregate)
    for slot in range(16):
        path = cache / f"g{slot:02d}.json"
        if path.is_file():
            original = json.loads(path.read_text())["rows"]
            if original != rows[slot*8:(slot+1)*8]:
                raise ValueError("E1 staging group differs from its published aggregate")
            path.unlink()
    if not any(cache.iterdir()):
        cache.rmdir()


def save_tensor(path, value):
    import torch
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def one_update(engine, spec, directory):
    import torch

    batch = json.loads(Path(spec["batch_receipt"]).read_text())
    anchor, exposure = spec["anchor"], spec["exposure"]
    path = Path(batch["raw_path"])
    if (anchor != batch["anchor"] or exposure != batch["exposure"]
            or file_sha(path) != batch["raw_sha256"]):
        raise ValueError("E1 batch/anchor binding differs")
    rows = read_rows(path)
    coeffs, intervention = branch_advantages(rows, spec["branch"], anchor["id"], exposure)
    pre = engine.snapshot()
    if pre["policy_sha256"] != batch["policy_sha256"] or pre["step"] != anchor["step"]:
        raise ValueError("Wrong E1 pre-update state")
    result = engine.update(rows, coeffs)
    post = engine.snapshot()
    if (post["step"] != pre["step"] + 1 or post["reference_sha256"] != pre["reference_sha256"]
            or result["optimizer_calls"] != 1 or result["scheduler_calls"] != 1):
        raise ValueError("E1 expected exactly one native update")
    delta = {k: (v - pre["policy"][k]) for k,v in post["policy"].items()}
    norm = math.sqrt(math.fsum(float(v.double().square().sum()) for v in delta.values()))
    if not math.isfinite(norm):
        raise ValueError("E1 update vector is nonfinite")
    policy_path, delta_path = directory/"policy.pt", directory/"delta.pt"
    save_tensor(policy_path, {k:post[k] for k in ("policy","policy_sha256","reference_sha256","step")})
    save_tensor(delta_path, delta)
    traces = result.pop("traces")
    save_json(directory/"probability_traces.json", traces)
    replay = None
    if (anchor["mode"]=="HISTORICAL_SATDOSE" and anchor["step"]==0 and spec["branch"]=="TRUE"
            and batch["rollout_source"]=="historical_rollout_replay"):
        pins = json.loads(Path(__file__).with_name("e1_historical_step1.json").read_text())
        old = pins[str(anchor["seed"])+("/T0" if exposure==0 else "/T1")]
        if old["policy_before_sha256"]!=pre["policy_sha256"]:
            raise ValueError("Historical replay reference bound to another starting policy")
        exact = {k:post[k]==old[k] for k in ("optimizer_sha256","scheduler_sha256")}
        exact["policy_sha256"] = post["policy_sha256"] == old["policy_after_sha256"]
        replay = dict(historical=old, exact=exact,
                      parameter_update_norm_abs_diff=abs(norm-old["parameter_update_norm"]),
                      status="EXACT_POST_POLICY_AND_ADAM" if all(exact.values()) else "NUMERICALLY_DIFFERENT")
    return dict(historical_comparison=replay,anchor=anchor, exposure=exposure, state_path=str(policy_path), file_sha256=file_sha(policy_path),
                policy_sha256=post["policy_sha256"], reference_sha256=post["reference_sha256"],
                raw_sha256=batch["raw_sha256"], raw_tokens_sha256=batch["tokens_sha256"],
                sampler_logprobs_sha256=batch["sampler_logprobs_sha256"],
                rollout_source=batch["rollout_source"], intervention=intervention,
                update=result, actual_delta_path=str(delta_path), actual_delta_sha256=file_sha(delta_path),
                delta_l2_norm=norm, pre_state={k:pre[k] for k in
                ("policy_sha256","reference_sha256","optimizer_sha256","scheduler_sha256","rng_sha256")},
                post_optimizer_sha256=post["optimizer_sha256"], post_scheduler_sha256=post["scheduler_sha256"])
