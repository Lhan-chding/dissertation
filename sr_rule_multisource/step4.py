"""Paired B_VALUES training on A100, stopping at the predeclared fourth update."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import importlib
import math
import sys
import tempfile
import time
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from sr_rule_mechanism.runtime.training import (
    Engine,
    load_json,
    publish,
    read_rows,
    require,
    sha,
    validate_raw,
    verify_files,
    write_json,
    write_rows,
)

from . import pilot_run as pilot
from .scoring import score

ARMS = ("ONE", "BI")
PILOT = Path("out")
DEST = Path("step4")
INITIAL = DEST / "initial"
KIT = Path("kit").resolve()
FROZEN = {
    "identity.json": "e2dd3da8d132037fa8cb5a9a538ea126469e0a10e2d88dbfe16c3b564441a9a0",
    "trajectory_index.json": "7ba079a2744248a15ca168ba4af2c751e2b117bf06392c004c757773a6179e5a",
    "g8_shadow.jsonl": "04d21d626bba3d5a29347b5784d00679ec6c67a8ff7e575237155bd649d326c4",
}
LEGACY = {
    "diagnostics/gpu_capacity_v2.py": (
        "d045e95d7b4de1e09585504aa56cb5097752aa6a648c7aedd4c5f22de5eb806c"
    ),
    "runtime_contract.py": "84b8ea2d1d70dc03de50ca7f17d5dff9b5e4be4227061efae0a23d661e514dd6",
    "adapter/training.py": "aac309a9cb1f3eee8e6371e4b588cc54154f7d1088282b8861f48dcf01fde3c7",
}
RECIPE = dict(temperature=1.0, top_p=1.0, top_k=0, max_new_tokens=1536, do_sample=True)
START_CODE = {
    "pilot_run.py": "c8876d44368c02ebb42a550ba6860055c4c2174a0793e3d88dd4b98bed1bf3c7",
    "policy_only.py": "a8b9be620761687371e60f13f62017cbba001ae471ba5b214e37eb0970dbe04e",
    "scoring.py": "7a9051ec544e8b6d1c0c5763608072c7e1e55b9a6a5145c6ab163385276efcb2",
    "backend.py": "a89b8de3a21ecd2da4d8f8ef9486ebf9c40355fd040ee3532b5457b07401913b",
    "data.py": "ee1e98fdac086db9a69d3f909606bb4bbe45dbbb8200d88076361a2596b3053d",
    "scorer.py": "e165c2bd55e606b09a79ab5641e93cb29b3f91ff44c1ca0fb2cfbe1ac35cd4d4",
    "training.py": "36b92dab35dd7cb2c79f438bfae977a17ed9817ffa7cfbf33214faf5b4a70aca",
    "training_backend.py": "043786ed5d3eba7d363f3b0b60a86dac5c74561c23b2e38a043095b0f94c3622",
}
PACKAGES = {
    "torch": "2.13.0",
    "transformers": "5.14.1",
    "peft": "0.19.1",
    "numpy": "2.5.2",
    "Pillow": "12.3.0",
    "accelerate": "1.14.0",
}
PILOT_RAW = "3a509b6e26490687051a0bf7fd72c49a566f83d9585844456950034da92a3e60"


def plan(kit):
    rows = read_rows(kit / "data/train.jsonl")
    groups = {s: [r for r in rows if r["step"] == s] for s in range(1, 5)}
    for step in groups.values():
        require([r["slot"] for r in step] == list(range(16)), "Changed G8 order")
        require(all(r["kl_keep"] == 1 for r in step), "Missing KL slot")
        for arm in ARMS:
            require(sum(r["policy_keep"][arm] for r in step) == 9, "Incorrect policy budget")
    require(len({r["key"] for block in groups.values() for r in block}) == 64, "Repeated input")
    return groups


def check_pair(cuda):
    require(
        cuda.is_available() and cuda.device_count() == 2 and cuda.current_device() == 0,
        "Training requires two visible GPUs, arithmetic on cuda:0",
    )
    props = [cuda.get_device_properties(i) for i in (0, 1)]
    names = [cuda.get_device_name(i) for i in (0, 1)]
    require(
        names == ["NVIDIA A100-SXM4-80GB"] * 2 and props[0].uuid != props[1].uuid,
        "Expected two distinct A100 SXM4 80GB cards",
    )
    require(
        all((p.major, p.minor) == (8, 0) and p.total_memory >= 78 * 1024**3 for p in props)
        and props[0].total_memory == props[1].total_memory,
        "Wrong CUDA capability or memory",
    )
    require(
        cuda.can_device_access_peer(0, 1) and cuda.can_device_access_peer(1, 0),
        "Bidirectional GPU peer access required",
    )
    return dict(
        status="GPU_PAIR_CAPABILITY_CHECKED",
        gpu_names=names,
        uuids=[str(p.uuid) for p in props],
        compute_capability=[8, 0],
        memory_bytes_each=props[0].total_memory,
        peer_0_to_1=True,
        peer_1_to_0=True,
        source_device="cuda:0",
        snapshot_device="cuda:1",
        cpu_offload=False,
        equivalence_verified=False,
    )


@contextmanager
def a100_pair(legacy):
    """Scope device admission to this A100 worker. Keep the native 48 GiB hook."""
    import torch

    sys.path.insert(0, str(legacy))
    try:
        storage = importlib.import_module("diagnostics.gpu_capacity_v2")
    finally:
        sys.path.pop(0)
    require(
        Path(storage.__file__).resolve() == legacy / "diagnostics/gpu_capacity_v2.py",
        "Unexpected storage module",
    )
    props = check_pair(torch.cuda)
    for i in range(2):
        require(torch.cuda.mem_get_info(i)[0] >= 75 * 1024**3, "GPU is no longer free")
    original = storage.validate_gpu_pair
    storage.validate_gpu_pair = lambda: check_pair(torch.cuda)
    try:
        yield props
    finally:
        storage.validate_gpu_pair = original


def verify_inputs(local_start=False):
    pilot.verify_kit(KIT)
    bundle, bindings, _, policies = pilot.assets(
        Path("direct").resolve(), Path("model").resolve(), start_only=local_start
    )
    if local_start:
        require(not PILOT.exists(), "Keep the pilot and independent START in separate roots")
        identity = dict(
            policies=policies,
            code=START_CODE,
            packages=PACKAGES,
            kit_sha256=pilot.KIT_DIGEST,
            snapshot=pilot.SNAPSHOT,
            train_seed=pilot.SEED,
            bindings_sha256=pilot.BINDINGS,
            checkpoint=pilot.POLICY_FILES["START"],
            commit=pilot.COMMITS["START"],
            recipe=RECIPE,
        )
    else:
        for name, digest in FROZEN.items():
            require(sha(PILOT / name) == digest, f"Changed pilot {name}")
        identity = load_json(PILOT / "identity.json")
    require(set(identity["code"]) == set(START_CODE), "Changed dependency list")
    for name, digest in START_CODE.items():
        path = Path(__file__).parent / name
        if not path.exists():
            path = Path("sr_rule_mechanism/runtime") / name
        require(sha(path) == digest, f"Changed pilot dependency {name}")
    for name, v in identity["packages"].items():
        require(version(name) == v, f"Changed {name} version")
    require(identity["policies"] == policies, "Wrong pilot policies")
    legacy = bundle / "reference/cluster_sources/locked_dependencies/legacy_files"
    for name, digest in LEGACY.items():
        require(sha(legacy / name) == digest, f"Changed native training dependency {name}")
    registration = dict(
        schema="B3-ONE-BI-step4-v1",
        pilot={"local_start": pilot.object_sha(identity)} if local_start else FROZEN,
        legacy=LEGACY,
        code=sha(__file__),
        seed=pilot.SEED,
        recipe=RECIPE,
        policies=policies,
        reference=bindings["starts"]["b0"]["reference_sha256"],
        steps=4,
        batch=128,
        kl_keep=16,
        policy_keep=9,
    )
    return identity, bundle, bindings, legacy, registration


def validate_batch(row, raw, policy, reference):
    n = 8 if "group_seed" in row else 1
    seed = pilot.seed_for(row)
    require(len(raw) == n, "Missing draw")
    public = pilot.public_input(KIT, row)
    expected = {k: public[k] for k in ("prompt", "image_file", "image_sha256")}
    for draw, r in enumerate(raw):
        validate_raw(r)
        require(
            r["group_size"] == n
            and r["group_row_index"] == draw
            and r["group_seed"] == r["draw_seed"] == seed
            and r["policy_sha256"] == policy
            and r["reference_sha256"] == reference
            and r["model_snapshot"] == pilot.SNAPSHOT,
            "Wrong sampling identity",
        )
        require(
            r["model_input"] == expected
            and r["assistant_prefill"] == "{"
            and r["run_root"] == public["root"]
            and all(r["sampling_parameters"][k] == v for k, v in RECIPE.items()),
            "Changed public input or sampling parameters",
        )


def score_batch(row, raw, arm, rec, code, matched=None):
    scores = []
    for draw, r in enumerate(raw):
        s = score(row, r["full_text"], r["finish_reason"], BUNDLE_PATH, d3=matched)
        s.update({k: row[k] for k in ("key", "root_id", "variant", "authority", "order")})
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
            arm=arm,
            draw=draw,
            trajectory_sha256=rec["sha256"],
            code_sha256=code,
            seed=str(pilot.seed_for(row)),
            request_id=f"{arm}/{row['key']}/{draw}",
        )
        scores.append(s)
    if "group_seed" not in row:
        return scores
    return [dict(s, mode="on_policy") for s in pilot.masked(row, scores) if s["arm"] == arm]


BUNDLE_PATH = Path("direct/sr_rule_mechanism_20261207/SR_RULE_MECHANISM_CODEX_20261207").resolve()


def local_batch(groups, identity, registration, arm):
    pairs = {(g["root_id"], g["authority"]): g for g in groups if g["variant"] == "D3"}
    batches = []
    for row in groups:
        raw, rec = pilot.trajectory(INITIAL, "START", row["slot"], row, identity)
        validate_batch(row, raw, registration["policies"]["START"], registration["reference"])
        scores = score_batch(
            row, raw, arm, rec, registration["code"], pairs.get((row["root_id"], row["authority"]))
        )
        batches.append((raw, scores, rec))
    require(len(batches) == 16, "Incomplete START")
    digest = hashlib.sha256("".join(b[2]["sha256"] for b in batches).encode()).hexdigest()
    return batches, digest


def first_batch(groups, identity, registration, arm):
    if "local_start" in registration.get("pilot", {}):
        batches, digest = local_batch(groups, identity, registration, arm)
        require(registration["initial_raw"] == digest, "Different shared START")
        return batches
    index = {
        r["key"]: r
        for r in load_json(PILOT / "trajectory_index.json")["records"]
        if r["identity"]["arm"] == "START"
    }
    shadow = {
        (s["key"], s["draw"]): s for s in read_rows(PILOT / "g8_shadow.jsonl") if s["arm"] == arm
    }
    require(len(shadow) == 128, "Invalid pilot shadow size")
    pairs = {(g["root_id"], g["authority"]): g for g in groups if g["variant"] == "D3"}
    batches = []
    for row in groups:
        raw, rec = pilot.trajectory(PILOT, "START", 96 + row["slot"], row, identity)
        require(index[row["key"]] == rec, "Stale pilot trajectory")
        validate_batch(row, raw, registration["policies"]["START"], registration["reference"])
        scores = score_batch(
            row, raw, arm, rec, registration["code"], pairs.get((row["root_id"], row["authority"]))
        )
        for s in scores:
            old = shadow[s["key"], s["draw"]]
            require(
                all(s[k] == v for k, v in old.items() if k not in ("mode", "code_sha256")),
                "Native score, mask, or advantage changed",
            )
        batches.append((raw, scores, rec))
    return batches


def capture(engine, arm, rows, folder, identity, training):
    """Only the current arm's committed policy can generate its next batch."""
    batches = []
    pairs = {(g["root_id"], g["authority"]): g for g in rows if g["variant"] == "D3"}
    for i, row in enumerate(rows):
        n = 8 if training else 1
        raw, rec = pilot.trajectory(folder, arm, i, row, identity, engine, KIT)
        validate_batch(row, raw, engine.backend.policy_sha256, engine.backend.reference_sha256)
        scores = score_batch(
            row, raw, arm, rec, identity["code"], pairs.get((row["root_id"], row["authority"]))
        )
        require(len(scores) == n, "Lost a score")
        batches.append((raw, scores, rec))
        print(arm, identity["phase"], i, round(rec["seconds"], 2), flush=True)
    return batches


def flat_batch(batches, groups, arm):
    from adapter.training import native_j_advantages

    originals, scores = [], []
    require(len(batches) == len(groups) == 16, "Expected 16 batches")
    for (raw, measurements, _), row in zip(batches, groups, strict=True):
        values = native_j_advantages([s["J_train"] for s in measurements])
        for r, s, nominal in zip(raw, measurements, values, strict=True):
            keep = row["policy_keep"][arm]
            require(
                s["key"] == row["key"]
                and s["arm"] == arm
                and s["kl_keep"] == 1
                and s["policy_keep"] == keep
                and s["mode"] == "on_policy"
                and math.isclose(nominal, s["adv_raw"], abs_tol=1e-12)
                and math.isclose(nominal * keep, s["adv_used"], abs_tol=1e-12),
                "G8 normalization or mask differs",
            )
            originals.append(dict(r, request_id=s["request_id"], root_id=row["root_id"]))
            scores.append(dict(s, adv_raw=nominal, adv_used=nominal * keep))
    require(
        len(originals) == 128 and sum(s["policy_keep"] for s in scores) == 72,
        "Incorrect contribution count",
    )
    return originals, scores


def advance(engine, batches, groups, arm):
    """Use the original order, denominator, sequence loss, gates and Adam step."""
    import torch

    originals, scores = flat_batch(batches, groups, arm)
    backend = engine.backend
    before = engine.ops.trainable_state(engine.model)
    require(
        set(before) == set(engine.parameters) == set(engine.reference) and len(before) == 496,
        "LoRA whitelist mismatch",
    )
    require(
        engine.optimizer.param_groups[0]["lr"] == 1e-5
        and not engine.model.training
        and not torch.backends.cuda.matmul.allow_tf32
        and not torch.backends.cudnn.allow_tf32,
        "Changed update recipe",
    )
    stats = []
    forward = backend.forward_original

    def record(row):
        tensors = forward(row)
        stats.append(backend.last_storage_stats)
        if len(stats) % 16 == 0:
            print(arm, engine.step + 1, "backward row", len(stats), flush=True)
        return tensors

    def check_snapshots(*_):
        require(
            [s["row_id"] for s in stats] == [r["request_id"] for r in originals],
            "Missing activation telemetry",
        )
        for entry in stats:
            backend.storage.validate_snapshot_stats(entry)

    backend.forward_original = record
    guard = engine.optimizer.register_step_pre_hook(check_snapshots)
    try:
        update = engine.update(originals, [s["adv_used"] for s in scores])
    finally:
        guard.remove()
        backend.forward_original = forward
    require(
        update["sequence_denominator"] == 128
        and update["backward_calls"] == 128
        and update["optimizer_calls"] == update["scheduler_calls"] == 1
        and update["policy_after_sha256"] == backend.policy_sha256,
        "Incorrect update",
    )
    after = engine.ops.trainable_state(engine.model)
    update["parameter_update_norm"] = math.sqrt(
        math.fsum((after[k].double() - v.double()).square().sum().item() for k, v in before.items())
    )
    traces = update.pop("traces")
    for t, s in zip(traces, scores, strict=True):
        require(t["row_id"] == s["request_id"], "Wrong loss trace")
        t.update(advantage=s["adv_used"], policy_keep=s["policy_keep"], kl_keep=1)
    return scores, traces, stats, update


def chain(root, identity):
    prior = None
    steps = []
    for step in range(1, 5):
        folder = root / f"step-{step:03d}"
        if not folder.exists():
            continue
        marker = load_json(folder / "COMMIT.json")
        require(
            step == len(steps) + 1
            and marker["identity"] == identity
            and marker["step"] == step
            and marker["previous_commit_sha256"] == prior
            and sha(folder / "state.pt") == marker["state_sha256"],
            "Broken step chain",
        )
        verify_files(folder, marker)
        update = load_json(folder / "UPDATE.json")
        expected = steps[-1]["policy_sha256"] if steps else identity["policies"]["START"]
        require(
            update["policy_before_sha256"] == expected
            and update["policy_after_sha256"] == marker["policy_sha256"]
            and marker["reference_sha256"] == identity["reference"],
            "Wrong policy lineage",
        )
        raw_index = load_json(folder / "raw_index.json")
        require(len(raw_index) == 16, "Incomplete batch index")
        for rec in raw_index:
            require(sha(Path(rec["file"])) == rec["sha256"], "Raw batch changed")
        steps.append(marker)
        prior = sha(folder / "COMMIT.json")
    return steps, prior


def train(arm, registration, bundle, bindings, legacy, groups, first):
    import torch

    root = DEST / arm
    identity = dict(registration, arm=arm, run_id=f"B3-v2/step4/b0/{arm}")
    steps, previous = chain(root, identity)
    if (root / "RESTORED.json").exists():
        require(
            len(steps) == 4 and load_json(root / "RESTORED.json")["commit"] == previous,
            "Changed restored endpoint",
        )
        return
    with a100_pair(legacy) as devices:
        engine = Engine(bundle, bindings, "b0", root / "worker", pilot.SEED, identity["run_id"])
        engine.runtime.identity.update(experiment_id="B3-v2-step4", arm=arm)
        require(engine.backend.policy_sha256 == identity["policies"]["START"], "Wrong fork")
        require(engine.step == 0 and not engine.optimizer.state, "Expected empty Adam state")
        initial = engine.snapshot()
        origin = load_json(Path(bindings["starts"]["b0"]["checkpoint"]).with_name("COMMIT.json"))
        for field in ("policy_sha256", "reference_sha256", "optimizer_sha256", "scheduler_sha256"):
            require(initial[field] == origin[field], f"Different initial {field}")
        del initial
        if steps:
            restore(engine, root, steps[-1])
        for step in range(len(steps) + 1, 5):
            start = time.monotonic()
            engine.backend.storage.gpu_peak_stats(reset=True)
            endpoint = dict(
                identity,
                phase=f"train-{step}",
                previous=previous,
                policies={arm: engine.backend.policy_sha256},
            )
            print(arm, step, "sampling" if step > 1 else "verified START replay", flush=True)
            cache = root / f"rollout-{step:03d}"
            batches = (
                first if step == 1 else capture(engine, arm, groups[step], cache, endpoint, True)
            )
            sampled = time.monotonic()
            print(arm, step, "update", flush=True)
            scores, traces, stats, update = advance(engine, batches, groups[step], arm)
            require(engine.step == step, "Adam cursor changed")
            update.update(
                devices=devices,
                peak=engine.backend.storage.gpu_peak_stats(),
                sample_seconds=sampled - start,
                update_seconds=time.monotonic() - sampled,
                reused_start=step == 1,
            )
            source = (INITIAL if "initial_raw" in registration else PILOT) if step == 1 else cache
            stage = Path(tempfile.mkdtemp(prefix=".commit-", dir=root))
            write_json(
                stage / "raw_index.json",
                [dict(rec, file=str(source / rec["file"])) for _, _, rec in batches],
            )
            write_rows(stage / "SCORES.jsonl", scores)
            write_rows(stage / "TRACES.jsonl", traces)
            write_rows(stage / "STORAGE.jsonl", stats)
            write_json(stage / "UPDATE.json", update)
            dest = root / f"step-{step:03d}"
            marker = publish(
                stage, dest, engine, identity, previous, [p.name for p in stage.iterdir()]
            )
            previous = sha(dest / "COMMIT.json")
            require(marker["policy_sha256"] == update["policy_after_sha256"], "Commit mismatch")
            print(arm, step, "committed", round(time.monotonic() - start, 1), flush=True)
        # Exercise a full reload, including the optimizer and both RNG streams.
        if len(steps) < 4:
            restore(engine, root, marker)
        require(torch.cuda.device_count() == 2, "Visibility changed")
        write_json(
            root / "RESTORED.json", dict(commit=previous, policy=engine.backend.policy_sha256)
        )


def restore(engine, root, marker):
    import torch

    path = root / f"step-{marker['step']:03d}" / "state.pt"
    require(sha(path) == marker["state_sha256"], "Changed checkpoint")
    state = torch.load(path, map_location="cpu", weights_only=True)
    require(
        state["run_id"] == engine.run_id
        and state["step"] == marker["step"]
        and state["train_seed"] == pilot.SEED
        and state["parent"] == "b0",
        "Wrong resume source",
    )
    for k in ("policy", "reference", "optimizer", "scheduler", "rng"):
        require(state[k + "_sha256"] == marker[k + "_sha256"], "State digest mismatch")
    engine.load_state(state)
    require(engine.backend.policy_sha256 == marker["policy_sha256"], "Restore mismatch")


def evaluate(arm, shard, registration, bundle, bindings):
    import torch

    require(torch.cuda.device_count() == 1, "DEV requires one GPU")
    root = DEST / arm
    identity = dict(registration, arm=arm, run_id=f"B3-v2/step4/b0/{arm}")
    steps, previous = chain(root, identity)
    require(
        len(steps) == 4 and load_json(root / "RESTORED.json")["commit"] == previous,
        "DEV requires restored step 4",
    )
    path = root / f"dev-{shard}"
    path.mkdir(exist_ok=True)
    engine = Engine(
        bundle, bindings, "b0", path / "worker", pilot.SEED, f"{identity['run_id']}/dev/{shard}"
    )
    saved = torch.load(root / "step-004/state.pt", map_location="cpu", weights_only=True)
    engine.load_policy(saved["policy"], source_step=4)
    pilot.compare_bits(saved["policy"], engine.parameters)
    require(engine.backend.policy_sha256 == steps[-1]["policy_sha256"], "Wrong DEV model")
    engine.runtime.identity.update(experiment_id="B3-v2-step4", arm=arm)
    endpoint = dict(
        identity,
        phase=f"dev-{shard}",
        previous=previous,
        policies={arm: engine.backend.policy_sha256},
    )
    dev = pilot.schedule(KIT)["START"][:96][shard::2]
    batches = capture(engine, arm, dev, path, endpoint, False)
    require(engine.backend.policy_sha256 == steps[-1]["policy_sha256"], "DEV changed policy")
    scores = [s for _, rows, _ in batches for s in rows]
    stable_rows(path / "scores.jsonl", scores)
    print("DEV complete", arm, shard, len(scores), flush=True)


def stable_rows(path, rows):
    if path.exists():
        require(read_rows(path) == rows, "Existing scores differ")
    else:
        write_rows(path, rows)


def collect(registration):
    from .step4_report import report

    train_rows, dev_rows = [], []
    outcomes = {}
    for arm in ARMS:
        root = DEST / arm
        identity = dict(registration, arm=arm, run_id=f"B3-v2/step4/b0/{arm}")
        steps, previous = chain(root, identity)
        require(len(steps) == 4, "Missing committed updates")
        outcomes[arm] = []
        for step in range(1, 5):
            directory = root / f"step-{step:03d}"
            train_rows.extend(read_rows(directory / "SCORES.jsonl"))
            outcomes[arm].append(load_json(directory / "UPDATE.json"))
        for shard in (0, 1):
            folder = root / f"dev-{shard}"
            endpoint = dict(
                identity,
                phase=f"dev-{shard}",
                previous=previous,
                policies={arm: steps[-1]["policy_sha256"]},
            )
            scores = read_rows(folder / "scores.jsonl")
            dev = pilot.schedule(KIT)["START"][:96][shard::2]
            for i, (row, s) in enumerate(zip(dev, scores, strict=True)):
                raw, rec = pilot.trajectory(folder, arm, i, row, endpoint)
                validate_batch(row, raw, steps[-1]["policy_sha256"], identity["reference"])
                require(
                    [s] == score_batch(row, raw, arm, rec, registration["code"]),
                    "DEV rescore mismatch",
                )
            dev_rows.extend(scores)
    stable_rows(DEST / "train_scores.jsonl", train_rows)
    stable_rows(DEST / "dev4.jsonl", dev_rows)
    if not (DEST / "updates.json").exists():
        write_json(DEST / "updates.json", outcomes)
    report(KIT, DEST)
    print("Verified", len(train_rows), len(dev_rows), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("verify", "start", "seal", "train", "dev", "collect"))
    parser.add_argument("--local-start", action="store_true")
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--shard", type=int, choices=(0, 1))
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True)
    initial = INITIAL / "identity.json"
    local = args.local_start or initial.exists()
    identity, bundle, bindings, legacy, reg = verify_inputs(local)
    groups = plan(KIT)
    register = DEST / "registration.json"
    if local:
        if args.action == "verify" and not initial.exists():
            require(not register.exists(), "Already registered")
            INITIAL.mkdir(exist_ok=True)
            write_json(initial, identity)
        require(load_json(initial) == identity, "Changed independent START")
        if args.action == "verify":
            print("Verified inputs for independent START", flush=True)
            return
        if args.action == "start":
            require(args.shard is not None and not register.exists(), "Bad START shard or sealed")
            args.arm = "START"
            states = {"START": bindings["starts"]["b0"]["checkpoint"]}
            with (INITIAL / f".{args.shard}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                pilot.worker(
                    args, KIT, INITIAL, {"START": groups[1]}, bundle, bindings, states, identity
                )
            return
        if args.action == "seal":
            for shard in (0, 1):
                require((INITIAL / f"START-{shard}.json").is_file(), "Missing START shard")
            _, digest = local_batch(groups[1], identity, reg, "ONE")
            print("Shared START", digest, "pilot raw match", digest == PILOT_RAW, flush=True)
            reg["initial_raw"] = digest
        else:
            reg["initial_raw"] = load_json(register)["initial_raw"]
    else:
        require(args.action not in ("start", "seal"), "Local START was not requested")
    if args.action in ("verify", "seal"):
        for arm in ARMS:
            batches = first_batch(groups[1], identity, reg, arm)
            print("Verified START", arm, len(batches), flush=True)
        if not register.exists():
            write_json(register, reg)
    require(load_json(register) == reg, "Different registration")
    if args.action == "collect":
        collect(reg)
    if args.action in ("train", "dev"):
        require(args.arm in ARMS, "Missing arm")
        root = DEST / args.arm
        root.mkdir(exist_ok=True)
        with (root / f".{args.action}-{args.shard}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.action == "train":
                require(args.shard is None, "Training is not sharded")
                first = first_batch(groups[1], identity, reg, args.arm)
                train(args.arm, reg, bundle, bindings, legacy, groups, first)
            else:
                require(args.shard is not None, "Missing DEV shard")
                evaluate(args.arm, args.shard, reg, bundle, bindings)


if __name__ == "__main__":
    main()
