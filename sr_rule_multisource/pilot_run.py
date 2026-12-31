"""SR-RULE B3 v2. One frozen sampling pass, with two offline policy masks."""

from __future__ import annotations

import argparse
import fcntl
import math
import sys
import time
from importlib.metadata import version
from pathlib import Path

from sr_rule_mechanism.runtime.backend import native_source
from sr_rule_mechanism.runtime.training import (
    Engine,
    load_json,
    object_sha,
    read_rows,
    require,
    sha,
    validate_raw,
    write_json,
    write_rows,
)

from .policy_only import COMMITS, STEPS, compare_bits, verify_payload
from .scoring import score

KIT_DIGEST = "f605cfe430aa653f0208accd0942a88f4210efac542bba3a28b157bb6fd006ad"
BINDINGS = "bcff61fff69bf04ee41c704d38c3eab8b76f8a2fa8da0465b1ce6e174db17298"
RUN = "SRRM20261207/B_VALUES/b0/r1/M50"
SNAPSHOT = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
SEED = 2026120711
POLICY_FILES = {
    "START": "4a8bee79515623acb32dab8c349b5c42005f7e466042f91a31d40fd26a190de1",
    "M50": "912172a29b6cb5c1f319f417bf407e91f078ac8f3b7d915f74ffc0c20786181d",
}


def verify_kit(kit):
    require(__debug__ and sha(kit / "SHA256SUMS") == KIT_DIGEST, "Wrong kit or optimized Python")
    for line in (kit / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        require(sha(kit / name) == digest, f"Changed kit file {name}")


def assets(root, model, *, start_only=False):
    """Use the committed step-zero policy as START with the original LoRA reference."""
    base = root / "sr_rule_mechanism_20261207"
    bundle = base / "SR_RULE_MECHANISM_CODEX_20261207"
    path = base / "run/resolved_bindings.json"
    require(sha(path) == BINDINGS, "Historical bindings changed")
    old = load_json(path)
    start = old["starts"]["b0"]
    adapter = root / "sr_f3_ce_protocol_fix_20261016/selected_v2/parents/SRF2_J6_s71001/adapter"
    deps = bundle / "reference/cluster_sources/locked_dependencies/legacy_files"
    checks = {
        adapter / "adapter_config.json": (
            "b4cd04ac2482b3615ccdbba959aa129201ea321b9e59e66245bdd80f41535568"
        ),
        adapter / "adapter_model.safetensors": (
            "501e9ff25dde77ab5c2042dba82236f74e8a39c5df89b5fb3ed1d2901314e5a0"
        ),
        bundle / "config/authority_templates.json": (
            "1f9abb3e7af7ecb91dfa5a0bdb3a6a5298542b245503ab86c46350697256bab8"
        ),
        bundle / "reference/provenance/RUN_BINDING.json": (
            "814a197ef38365a835abe3c6b6f2d343f425b8f5b9711057fdca25a3b8baca91"
        ),
        deps / "gpu_production_v2/backend.py": (
            "f98c54459ab5c50bdfb71039e8b162ba2ffed7bcd83fa3db550818c4b9d0f654"
        ),
    }
    checks.update({model / name: digest for name, digest in old["base_files"].items()})
    for file, digest in checks.items():
        require(sha(file) == digest, f"Asset mismatch {file}")
    native = native_source(bundle, root / "sr_f6_code_b7e7b06/src")
    require(old["snapshot"] == SNAPSHOT, "Wrong Qwen snapshot")
    import torch

    # Use the historical hash function from the authenticated source tree.
    sys.path.insert(0, str(native))
    try:
        from mm_core import training
    finally:
        sys.path.pop(0)
    require(Path(training.__file__).resolve() == native / "mm_core/training.py", "Wrong hash code")
    states, policies = {}, {}
    for arm, step in STEPS.items():
        if start_only and arm != "START":
            continue
        directory = base / "run/paths/B_VALUES/b0/r1/M50" / f"step-{step:03d}"
        marker = directory / "COMMIT.json"
        require(sha(marker) == COMMITS[arm], "Bad step receipt")
        receipt = load_json(marker)
        identity = receipt["identity"]
        state = directory / "policy.pt"
        require(
            identity["run_id"] == RUN
            and identity["train_seed"] == SEED
            and identity["bindings_sha256"] == BINDINGS
            and receipt["step"] == step
            and receipt["reference_sha256"] == start["reference_sha256"]
            and sha(state) == POLICY_FILES[arm],
            "Wrong historical endpoint",
        )
        payload = torch.load(state, map_location="cpu", weights_only=True)
        verify_payload(payload, receipt, training.state_hash)
        del payload
        states[arm] = str(state)
        policies[arm] = receipt["policy_sha256"]
    require(start["policy_sha256"] == policies["START"], "Wrong initial policy")
    bindings = dict(
        base_model=str(model),
        native_src=str(native),
        starts={
            "b0": dict(
                start,
                checkpoint=states["START"],
                parent_adapter=str(adapter),
                file_sha256=sha(states["START"]),
            )
        },
    )
    return bundle, bindings, states, policies


def schedule(kit):
    folder = kit / "data"
    dev = read_rows(folder / "dev.jsonl")
    pair = read_rows(folder / "dev_pair.jsonl")
    first = [r for r in read_rows(folder / "train.jsonl") if r["step"] == 1]
    require(
        len(dev) == 96 and len(pair) == 64 and [r["slot"] for r in first] == list(range(16)),
        "Bad pilot schedule",
    )
    return {"START": dev + first, "M50": pair + dev}


def public_input(kit, row):
    import bridge

    folder = kit / "data"
    p = bridge.public(row, folder)
    image = Path(p["image_path"])
    require(
        image.parent == folder / "img"
        and sha(image) == row["image_sha256"]
        and p["assistant_prefill"] == "{",
        "Invalid public inputs",
    )
    return dict(
        prompt=p["prompt"],
        assistant_prefill="{",
        image_file=str(image.relative_to(folder)),
        image_sha256=row["image_sha256"],
        root=str(folder),
    )


def masked(row, scores):
    require(len(scores) == 8, "G8 incomplete")
    j = sum(s["J_train"] for s in scores)
    f = 8 * sum(s["target"] * s["J_train"] for s in scores) - j * sum(s["target"] for s in scores)
    for arm in ("ONE", "BI"):
        keep = row["policy_keep"][arm]
        for s in scores:
            advantage = (8 * s["J_train"] - j) / math.sqrt(j * (8 - j)) if 0 < j < 8 else 0.0
            yield dict(
                s,
                arm=arm,
                F=f,
                step=row.get("step", 1),
                slot=row["slot"],
                policy_keep=keep,
                kl_keep=1,
                group_seed=row["group_seed"],
                mode="counterfactual_mask",
                adv_raw=advantage,
                adv_used=advantage * keep,
            )


def seed_for(row):
    value = row["group_seed"] if "group_seed" in row else row["seeds"][0]
    require(
        isinstance(value, str) and value.isascii() and value.isdecimal() and int(value) < 2**63,
        "Invalid RNG seed",
    )
    return int(value)


def generate(engine, kit, row, seed, n):
    public = public_input(kit, row)
    backend = engine.backend
    prepared = backend.prepare(public)
    chat, inputs = prepared["chat_text"], prepared["inputs"]
    decoded = engine.runtime.processor.tokenizer.decode(
        inputs["input_ids"][0].tolist(),
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )
    for text in (chat, decoded):
        require(
            text.count(public["prompt"]) == 1
            and text.endswith("{")
            and not text.endswith("{{")
            and row["key"] not in text
            and public["image_file"] not in text,
            "Prompt mismatch",
        )
    require(
        inputs["pixel_values"].numel() > 0 and inputs["image_grid_thw"].shape[0] == 1,
        "Missing or repeated image",
    )
    # The native kernel seeds a single batched RNG with seeds[0]. Draw indices
    # are just slot identifiers. No independent per-draw seeds are supplied by v2.
    raw = backend.generate(public, seed, [seed] * n)
    require(len(raw) == n, "Missing draw")
    for draw, r in enumerate(raw):
        validate_raw(r)
        require(
            r["group_seed"] == seed
            and r["group_row_index"] == draw
            and r["group_size"] == n
            and r["prompt_tensor_hash"] == prepared["routing"]["input_tensor_hash"]
            and r["assistant_prefill"] == "{"
            and r["max_new_tokens"] == 1536,
            "Draw or prompt changed",
        )
    return raw


def trajectory(out, arm, index, row, identity, engine=None, kit=None):
    """Retain each full native batch before scoring. Never reissue an uncertain attempt."""
    folder = out / "raw" / arm / f"{index:03d}"
    folder.mkdir(exist_ok=True, parents=True)
    receipt, path = folder / "complete.json", folder / "raw.jsonl"
    n, seed = (8 if "group_seed" in row else 1), seed_for(row)
    expected = dict(
        run=object_sha(identity), arm=arm, input_sha256=object_sha(row), seed=str(seed), n=n
    )
    if not receipt.exists():
        require(engine is not None, "Incomplete pilot")
        write_json(folder / "intent.json", expected)
        start = time.monotonic()
        raw = generate(engine, kit, row, seed, n)
        elapsed = time.monotonic() - start
        write_rows(path, raw)
        write_json(receipt, dict(identity=expected, sha256=sha(path), seconds=elapsed))
    rec = load_json(receipt)
    require(rec["identity"] == expected and rec["sha256"] == sha(path), "Cache mismatch")
    raw = read_rows(path)
    require(
        len(raw) == n and all(r["policy_sha256"] == identity["policies"][arm] for r in raw),
        "Invalid trajectory",
    )
    return raw, dict(rec, file=str(path.relative_to(out)), key=row["key"])


def worker(args, kit, out, jobs, bundle, bindings, states, identity):
    import torch

    arm, shard = args.arm, args.shard
    tag = f"{arm}-{shard}"
    require(torch.cuda.device_count() == 1, "Expose exactly one GPU")
    started = time.monotonic()
    engine = Engine(bundle, bindings, "b0", out / "workers" / tag, SEED, f"B3-v2/{tag}")
    state = torch.load(states[arm], map_location="cpu", weights_only=True)
    if arm == "M50":
        engine.load_policy(state["policy"], source_step=24)
    compare_bits(state["policy"], engine.parameters)
    del state
    require(engine.backend.policy_sha256 == identity["policies"][arm], "Policy mismatch")
    engine.runtime.identity.update(experiment_id="B3-v2", arm=arm, step=STEPS[arm])
    recipe = engine.runtime.generation_config
    require(
        (recipe.temperature, recipe.top_p, recipe.top_k, recipe.max_new_tokens) == (1, 1, 0, 1536),
        "Changed sampling recipe",
    )
    print(tag, "loaded", flush=True)
    timing = dict(cold_seconds=time.monotonic() - started, device=torch.cuda.get_device_name())
    for i in range(shard, len(jobs[arm]), 2):
        _, rec = trajectory(out, arm, i, jobs[arm][i], identity, engine, kit)
        print(tag, i, rec["key"], round(rec["seconds"], 2), flush=True)
    require(engine.backend.policy_sha256 == identity["policies"][arm], "Policy changed")
    timing.update(
        peak_bytes=torch.cuda.max_memory_allocated(), total_seconds=time.monotonic() - started
    )
    if not (out / f"{tag}.json").exists():
        write_json(out / f"{tag}.json", timing)


def collect(kit, out, jobs, bundle, identity):
    from .report import pack, report

    start = time.monotonic()
    panels = {"dev0": [], "pair0": [], "g8_shadow": []}
    index = []
    matched = {
        (r["root_id"], r["authority"]): r
        for r in jobs["START"]
        if "group_seed" in r and r["variant"] == "D3"
    }
    for arm, rows in jobs.items():
        for i, row in enumerate(rows):
            raw, rec = trajectory(out, arm, i, row, identity)
            index.append(rec)
            scores = []
            for draw, r in enumerate(raw):
                validate_raw(r)
                s = score(
                    row,
                    r["full_text"],
                    r["finish_reason"],
                    bundle,
                    d3=matched.get((row["root_id"], row["authority"])),
                )
                s.update({k: row[k] for k in ("key", "root_id", "authority", "order", "variant")})
                s.update(
                    {
                        k: r[k]
                        for k in (
                            "full_text",
                            "finish_reason",
                            "truncated",
                            "completion_token_count",
                            "policy_sha256",
                            "reference_sha256",
                            "prompt_tensor_hash",
                        )
                    }
                )
                s.update(
                    draw=draw,
                    seed=str(seed_for(row)),
                    trajectory_sha256=rec["sha256"],
                    code_sha256=identity["code_sha256"],
                    arm=arm,
                )
                scores.append(s)
            if "group_seed" in row:
                panels["g8_shadow"].extend(masked(row, scores))
            else:
                panels["pair0" if row["variant"] == "D2" else "dev0"].extend(scores)
    for name, rows in panels.items():
        path = out / f"{name}.jsonl"
        if path.exists():
            require(read_rows(path) == rows, "Different scores on replay")
        else:
            write_rows(path, rows)
    if not (out / "trajectory_index.json").exists():
        write_json(
            out / "trajectory_index.json",
            dict(records=index, scoring_seconds=time.monotonic() - start),
        )
    report(kit, out)
    print(pack(kit, out))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("verify", "worker", "collect"))
    parser.add_argument("--arm", choices=tuple(STEPS))
    parser.add_argument("--shard", type=int, choices=(0, 1))
    args = parser.parse_args()
    kit, out = Path("kit").resolve(), Path("out").resolve()
    out.mkdir(exist_ok=True)
    verify_kit(kit)
    jobs = schedule(kit)
    bundle, bindings, states, policies = assets(Path("direct").resolve(), Path("model").resolve())
    code = {
        p.name: sha(p)
        for folder in (Path(__file__).parent, Path("sr_rule_mechanism/runtime"))
        for p in folder.glob("*.py")
        if p.stem
        in (
            "pilot_run",
            "policy_only",
            "scoring",
            "backend",
            "training",
            "training_backend",
            "data",
            "scorer",
        )
    }
    identity = dict(
        policies=policies,
        bindings_sha256=BINDINGS,
        commits=COMMITS,
        inference_files=POLICY_FILES,
        snapshot=SNAPSHOT,
        code=code,
        code_sha256=object_sha(code),
        kit_sha256=KIT_DIGEST,
        recipe="FP32 native G1/G8, no updates",
        train_seed=SEED,
        packages={
            k: version(k)
            for k in ("torch", "transformers", "peft", "numpy", "Pillow", "accelerate")
        },
    )
    path = out / "identity.json"
    if args.action == "verify" and not path.exists():
        write_json(path, identity)
    require(load_json(path) == identity, "Changed pilot identity")
    if args.action == "worker":
        require(args.arm is not None and args.shard is not None, "Missing shard or policy")
        with (out / f".{args.arm}-{args.shard}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            worker(args, kit, out, jobs, bundle, bindings, states, identity)
    elif args.action == "collect":
        collect(kit, out, jobs, bundle, identity)


if __name__ == "__main__":
    main()
