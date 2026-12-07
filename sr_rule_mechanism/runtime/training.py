"""Run a frozen SR-RULE training segment and publish each update atomically."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
from pathlib import Path
import uuid

from .training_backend import Engine, require


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def object_sha(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def sync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_json(path, value):
    with path.open("x", encoding="utf8") as stream:
        stream.write(canonical(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def write_rows(path, rows):
    with path.open("x", encoding="utf8") as stream:
        for row in rows:
            stream.write(canonical(row) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def load_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def read_rows(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def summarize_group(group, scores, arm):
    from adapter.training import native_j_advantages

    rewards = [int(s["J"]) for s in scores]
    target = [int(s["c_strict"]) for s in scores]
    known = [bool(s["c_known"]) for s in scores]
    nominal = native_j_advantages(rewards)
    masked = arm == "MZERO_L" and group["authority"] in ("list", "report")
    effective = [0.0] * 8 if masked else nominal.copy()
    j_mean, c_mean = sum(rewards) / 8, sum(target) / 8
    d_nominal = sum(a * (c - c_mean) for a, c in zip(nominal, target, strict=True))
    d_effective = sum(a * (c - c_mean) for a, c in zip(effective, target, strict=True))
    known_correct = sum(c for c, k in zip(target, known, strict=True) if k)
    if not all(known):
        semantic = "UNKNOWN_PRESENT"
    elif 0 < known_correct < 8:
        semantic = "KNOWN_MIXED"
    else:
        semantic = "ALL_KNOWN_CORRECT" if known_correct else "ALL_KNOWN_WRONG"
    result = {key: group.get(key) for key in (
        "task", "parent", "train_seed", "replicate", "step", "slot", "root_id", "group_id",
        "structure", "direction", "aggregate", "authority", "planned_conflict", "input_id",
        "case_id", "request_ids", "group_seed", "draw_seeds")}
    result.update(arm=arm, input_sha256=object_sha([group["prompt"], group["image_sha256"], group["assistant_prefill"]]),
                  J=rewards, c_strict=target, c_known=known, reward_mean=j_mean,
                  reward_population_std=math.sqrt(sum((x-j_mean)**2 for x in rewards) / 8),
                  advantage_nominal=nominal, advantage_effective=effective,
                  coefficient_transform="ZERO_ALTERNATE" if masked else "NATIVE",
                  zeroed_authority_group=masked, permutation_indices=None,
                  covariance_nominal=d_nominal / 8, covariance_effective=d_effective / 8,
                  d_nominal=d_nominal, d_effective=d_effective, d_basis="c_strict_unknown_zero",
                  J_mixed=0 < sum(rewards) < 8, strict_success_count=sum(target),
                  known_correct_count=known_correct, known_wrong_count=sum(known)-known_correct,
                  unknown_count=8-sum(known), semantic_group_state=semantic,
                  reward_group_state="MIXED" if 0 < sum(rewards) < 8 else ("ALL_ONE" if j_mean else "ALL_ZERO"),
                  sequence_denominator=128, seed_semantics=group.get("draw_seed_semantics"),
                  update_receipt_ref="UPDATE.json")
    return result


def validate_raw(row):
    tokens = row["tokens"]
    require(row["generation_status"] == "COMPLETE" and not row["technical_validation_errors"]
            and row["finish_reason"] in ("balanced", "eos", "length"), "Incomplete sampler draw")
    require(tokens == row["raw_tokens"] and 0 < len(tokens) <= 1536 and
            len(tokens) == row["completion_token_count"] == len(row["sampler_logprobs"])
            and all(type(t) is int and t >= 0 for t in tokens)
            and all(math.isfinite(p) for p in row["sampler_logprobs"]), "Invalid token capture")
    require(row["sampler_logprob_source"] == "actual_generate_raw_logits_selected_token" and
            row["full_text"] == row["assistant_prefill"] + row["generated_text"], "Invalid sampler provenance")


def group_raw(engine, group, root, cache, endpoint):
    group_path = cache / f"g{group['slot']:02d}"
    receipt = group_path / "COMPLETE.json"
    identity = dict(keys=group["request_ids"], group_sha256=object_sha(group), **endpoint)
    if group_path.exists():
        saved = load_json(receipt)
        require(saved["identity"] == identity and sha(group_path / "RAW.jsonl") == saved["raw_sha256"],
                "Cached training G8 differs from frozen assignment")
        return read_rows(group_path / "RAW.jsonl")
    staging = cache / f".g{group['slot']:02d}-{uuid.uuid4().hex}"
    staging.mkdir()
    rows = engine.sample_group(group, root)
    require([r["request_id"] for r in rows] == group["request_ids"], "G8 order differs")
    for draw, row in enumerate(rows):
        validate_raw(row)
        require(row["group_size"] == 8 and row["group_row_index"] == draw
                and row["group_seed"] == group["group_seed"] and row["draw_seed"] == group["draw_seeds"][draw],
                "Frozen group RNG or draw ordering differs")
        # Preserve the capture's original endpoint, including on cache reentry.
        require(all(row.get(k, v) == v for k, v in endpoint.items()), "Sampled endpoint changed")
        row.update(**endpoint, task=group["task"], parent=group["parent"],
                   step=group["step"], train_seed=group["train_seed"], arm=group["arm"],
                   replicate=group["replicate"])
    write_rows(staging / "RAW.jsonl", rows)
    write_json(staging / "COMPLETE.json", dict(identity=identity, raw_sha256=sha(staging / "RAW.jsonl")))
    sync_directory(staging)
    staging.rename(group_path)
    sync_directory(cache)
    return rows


def publish(stage, destination, engine, identity, previous_sha, artifacts):
    import torch

    state = engine.snapshot()
    with (stage / "state.pt").open("xb") as stream:
        torch.save(state, stream)
        stream.flush()
        os.fsync(stream.fileno())
    marker = dict(schema="srrm-step-commit-v1", identity=identity, step=engine.step,
                  previous_commit_sha256=previous_sha, state_sha256=sha(stage / "state.pt"),
                  artifact_sha256={name: sha(stage / name) for name in artifacts},
                  **{k: state[k] for k in ("policy_sha256", "reference_sha256", "optimizer_sha256",
                                           "scheduler_sha256", "rng_sha256")})
    write_json(stage / "COMMIT.json", marker)
    sync_directory(stage)
    stage.rename(destination)
    sync_directory(destination.parent)
    return marker


KEEP_STEPS = (0, 2, 8, 16, 24)


def verify_files(directory, marker):
    for name, expected in marker["artifact_sha256"].items():
        require(Path(name).name == name and sha(directory / name) == expected,
                f"Committed artifact digest differs: {name}")


def remove_owned_tree(path):
    require(not path.is_symlink() and path.is_dir(), "Unexpected training temporary path")
    shutil.rmtree(path)
    sync_directory(path.parent)


def clean_committed_work(directory, step):
    # The writer holds the scientific path lock. These copies only live until publication.
    cache = directory / "rollouts" / f"step-{step:03d}"
    if cache.exists():
        remove_owned_tree(cache)
    patterns = [f".step-{step:03d}-*"] if step else [".genesis-*"]
    for pattern in patterns:
        for temporary in directory.glob(pattern):
            if re.fullmatch(r"\.(?:step-[0-9]{3}|genesis)-[0-9a-f]{32}", temporary.name):
                remove_owned_tree(temporary)


def retire_intermediate_states(directory, key_step, engine):
    """Retain signed trajectories + RNG, remove full duplicates only after a verified key restore."""
    import torch

    if key_step not in KEEP_STEPS[1:]:
        return
    anchor = KEEP_STEPS[KEEP_STEPS.index(key_step) - 1]
    key_dir = directory / f"step-{key_step:03d}"
    previous_dir = directory / f"step-{anchor:03d}"
    states = [(idx, directory / f"step-{idx:03d}") for idx in range(anchor + 1, key_step)]
    if not any((d / "state.pt").exists() for _, d in states):
        return
    for full in (previous_dir, key_dir):
        require(sha(full / "state.pt") == load_json(full / "COMMIT.json")["state_sha256"],
                "Retention anchor lost")
    saved = torch.load(key_dir / "state.pt", map_location="cpu", weights_only=True)
    engine.load_state(saved)
    require(engine.step == key_step and engine.backend.policy_sha256 == saved["policy_sha256"],
            "Key checkpoint failed independent reload")
    for idx, d in states:
        state_path = d / "state.pt"
        if not state_path.exists():
            continue
        marker = load_json(d / "COMMIT.json")
        verify_files(d, marker)
        require(sha(state_path) == marker["state_sha256"], "Intermediate state changed")
        record = dict(retention="REPLAY_ONLY", replay_verification="NOT_RUN", step=idx,
                      full_anchor_step=anchor, verified_next_key=key_step,
                      expected_policy_sha256=marker["policy_sha256"],
                      expected_optimizer_sha256=marker["optimizer_sha256"],
                      expected_rng_sha256=marker["rng_sha256"])
        ledger = d / "RETENTION.json"
        if ledger.exists():
            require(load_json(ledger) == record, "Retention ledger differs")
        else:
            # Publish atomically so process termination cannot expose a partial ledger.
            pending = d / (".retention-" + uuid.uuid4().hex)
            write_json(pending, record)
            pending.replace(ledger)
            sync_directory(d)
        state_path.unlink()
        sync_directory(d)


def segment(job):
    from .data import training_groups
    from .scorer import score_response
    import torch

    bundle = Path(job["bundle"]).resolve(strict=True)
    root = Path(job["run_root"]).resolve(strict=True)
    bindings_path = Path(job["bindings"]).resolve(strict=True)
    config = load_json(bundle / "config/run_matrix.json")
    fields = ("task", "parent", "replicate", "arm")
    path, = [row for row in config if all(row[k] == job[k] for k in fields)]
    identity = {k: path[k] for k in (*fields, "train_seed", "run_id")}
    freeze = root / "DESIGN_FREEZE.json"
    identity.update(bindings_sha256=sha(bindings_path), design_freeze_sha256=sha(freeze))
    first, last = job["first_step"], job["last_step"]
    require(type(first) is int and type(last) is int and 1 <= first <= last <= path["steps"],
            "Segment outside registered 24 steps")
    directory = root / "paths" / path["task"] / path["parent"] / f"r{path['replicate']}" / path["arm"]
    directory.mkdir(parents=True, exist_ok=True)
    def step_dir(step):
        return directory / f"step-{step:03d}"

    with (directory / ".writer.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cursor, previous_sha, marker = -1, None, None
        while cursor < last and step_dir(cursor + 1).is_dir():
            cursor += 1
            commit = step_dir(cursor) / "COMMIT.json"
            marker = load_json(commit)
            require(marker["identity"] == identity and marker["step"] == cursor
                    and marker["previous_commit_sha256"] == previous_sha, "Broken training COMMIT chain")
            previous_sha = sha(commit)
        require(cursor >= first - 1 or (cursor == -1 and first == 1), "Missing previous segment")
        if cursor >= 0:
            full_state = step_dir(cursor) / "state.pt"
            if full_state.exists():
                require(sha(full_state) == marker["state_sha256"], "State byte digest differs")
            else:
                require(cursor == last and load_json(step_dir(cursor) / "RETENTION.json")["retention"] == "REPLAY_ONLY",
                        "Missing rolling checkpoint")
        if cursor == last:
            verify_files(step_dir(cursor), marker)
            if cursor in KEEP_STEPS[1:]:
                anchor = KEEP_STEPS[KEEP_STEPS.index(cursor) - 1]
                if any((step_dir(i) / "state.pt").exists() for i in range(anchor + 1, cursor)):
                    engine = Engine(bundle, load_json(bindings_path), path["parent"], directory,
                                    path["train_seed"], path["run_id"])
                    retire_intermediate_states(directory, cursor, engine)
            clean_committed_work(directory, cursor)
            return marker
        engine = Engine(bundle, load_json(bindings_path), path["parent"], directory,
                        path["train_seed"], path["run_id"])
        if cursor >= 0:
            state = torch.load(step_dir(cursor) / "state.pt", map_location="cpu", weights_only=True)
            require(state["run_id"] == path["run_id"] and state["step"] == cursor
                    and state["policy_sha256"] == marker["policy_sha256"], "Wrong resume endpoint")
            engine.load_state(state)
            del state
            retire_intermediate_states(directory, cursor, engine)
            clean_committed_work(directory, cursor)
        else:
            stage = directory / f".genesis-{uuid.uuid4().hex}"
            stage.mkdir()
            publish(stage, step_dir(0), engine, identity, None, [])
            previous_sha = sha(step_dir(0) / "COMMIT.json")
            cursor = 0
        images = root / "images"
        images.mkdir(parents=True, exist_ok=True)
        for step in range(cursor + 1, last + 1):
            stage = directory / f".step-{step:03d}-{uuid.uuid4().hex}"
            cache = directory / "rollouts" / f"step-{step:03d}"
            stage.mkdir()
            cache.mkdir(parents=True, exist_ok=True)
            groups = training_groups(bundle, images, path["task"], path["parent"], path["replicate"],
                                     path["arm"], step, font=job.get("font"))
            require(len(groups) == 16 and [g["slot"] for g in groups] == list(range(16))
                    and len({rid for g in groups for rid in g["request_ids"]}) == 128, "Invalid 16G8 plan")
            endpoint = dict(policy_sha256=engine.backend.policy_sha256,
                            reference_sha256=engine.backend.reference_sha256)
            write_json(stage / "INTENT.json", dict(identity=identity, step=step, previous_commit_sha256=previous_sha,
                                                  group_sha256=[object_sha(g) for g in groups], **endpoint))
            write_rows(stage / "CASES.jsonl", groups)
            all_raw, all_scores, diagnostics, advantages = [], [], [], []
            for group in groups:
                raw = group_raw(engine, group, images, cache, endpoint)
                scores = [dict(score_response(r["full_text"], group["private_case"], finish_reason=r["finish_reason"], bundle=bundle),
                               request_id=r["request_id"]) for r in raw]
                stats = summarize_group(group, scores, path["arm"])
                stats.update(endpoint)
                all_raw.extend(dict(r, J=s["J"]) for r, s in zip(raw, scores, strict=True))
                all_scores.extend(scores)
                diagnostics.append(stats)
                advantages.extend(stats["advantage_effective"])
            write_rows(stage / "RAW.jsonl", all_raw)
            write_rows(stage / "SCORES.jsonl", all_scores)
            write_rows(stage / "GROUPS.jsonl", diagnostics)
            update = engine.update(all_raw, advantages, images)
            write_rows(stage / "TRACES.jsonl", update.pop("traces"))
            write_json(stage / "UPDATE.json", update)
            rng = engine.ops.capture_rng()
            n = rng["numpy"]
            rng["numpy"] = (n[0], n[1].tolist(), n[2], n[3], n[4])
            with (stage / "RNG.pt").open("xb") as stream:
                torch.save(rng, stream)
                stream.flush()
                os.fsync(stream.fileno())
            require(engine.step == step, "Unexpected update cursor")
            artifacts = ["INTENT.json", "CASES.jsonl", "RAW.jsonl", "SCORES.jsonl", "GROUPS.jsonl",
                         "TRACES.jsonl", "UPDATE.json", "RNG.pt"]
            marker = publish(stage, step_dir(step), engine, identity, previous_sha, artifacts)
            previous_sha = sha(step_dir(step) / "COMMIT.json")
            retire_intermediate_states(directory, step, engine)
            clean_committed_work(directory, step)
            print(canonical(dict(event="STEP_COMMITTED", run_id=path["run_id"], step=step,
                                 commit_sha256=previous_sha)), flush=True)
        return marker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job-json", required=True, type=Path)
    args = parser.parse_args()
    print(canonical(segment(load_json(args.job_json))))


if __name__ == "__main__":
    from .campaign import speed_runtime
    speed_runtime().launch('train')
