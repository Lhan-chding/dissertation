"""Replay a committed first update on the same dual GPU allocation in isolated scratch."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback

from sr_rule_mechanism.runtime import training

DIGESTS = ("policy_sha256", "reference_sha256", "optimizer_sha256", "scheduler_sha256", "rng_sha256")
MODES = ("baseline", "optimized")


def synchronize(torch):
    for device in range(torch.cuda.device_count()):
        torch.cuda.synchronize(device)


def replay(run, cell, mode, scratch):
    started = time.monotonic()
    import torch
    from sr_rule_mechanism.runtime.training_backend import Engine, require
    from .train import enable

    require(torch.cuda.is_available() and torch.cuda.device_count() == 2, "A two-GPU allocation is required")
    freeze = training.load_json(run / "DESIGN_FREEZE.json")
    bundle = Path(freeze["bundle"]).resolve(strict=True)
    paths = training.load_json(bundle / "config/run_matrix.json")
    path, = [p for p in paths if p["run_id"] == "SRRM20261207/" + cell]
    live = run / "paths" / cell
    zero, one = live / "step-000", live / "step-001"
    front = training.load_json(zero / "COMMIT.json")
    expected = training.load_json(one / "COMMIT.json")
    zero_sha = training.sha(zero / "COMMIT.json")
    require(front["step"] == 0 and expected["step"] == 1 and front["identity"] == expected["identity"]
            and front["identity"]["run_id"] == path["run_id"] and expected["previous_commit_sha256"] == zero_sha,
            "Committed step pair differs")
    bindings = run / "resolved_bindings.json"
    require(front["identity"]["design_freeze_sha256"] == training.sha(run / "DESIGN_FREEZE.json")
            and front["identity"]["bindings_sha256"] == training.sha(bindings), "Freeze/bindings differ")
    require(front["state_sha256"] == training.sha(zero / "state.pt"), "Genesis state file changed")
    for name in ("RAW.jsonl", "GROUPS.jsonl", "TRACES.jsonl", "UPDATE.json"):
        require(training.sha(one / name) == expected["artifact_sha256"][name], f"Changed input {name}")
    raw = training.read_rows(one / "RAW.jsonl")
    groups = training.read_rows(one / "GROUPS.jsonl")
    ids = [r["request_id"] for r in raw]
    require(len(groups) == 16 and len(raw) == len(set(ids)) == 128 and
            all(len(g["advantage_effective"]) == len(g["request_ids"]) == 8 for g in groups)
            and [rid for g in groups for rid in g["request_ids"]] == ids, "Invalid registered G8 order")
    advantages = [a for g in groups for a in g["advantage_effective"]]
    if mode == "optimized":
        enable()
    require(getattr(Engine.update, "_srrm_single_reference", False) == (mode == "optimized"),
            "Unexpected active training update implementation")

    engine = Engine(bundle, training.load_json(bindings), path["parent"], scratch / "runtime",
                    path["train_seed"], path["run_id"])
    state = torch.load(zero / "state.pt", map_location="cpu", weights_only=True)
    require(state["run_id"] == path["run_id"] and state["step"] == 0
            and all(state[key] == front[key] for key in DIGESTS), "Wrong start state")
    engine.load_state(state)
    del state
    synchronize(torch)
    ready = time.monotonic()
    for device in range(2):
        torch.cuda.reset_peak_memory_stats(device)
    result = engine.update(raw, advantages, run / "images")
    synchronize(torch)
    updated = time.monotonic()

    # Use the production state/traces codec. This private checkpoint disappears
    # after validation, while the source transactions are opened only for reads.
    stage = scratch / "stage"
    stage.mkdir()
    training.write_rows(stage / "TRACES.jsonl", result.pop("traces"))
    training.write_json(stage / "UPDATE.json", result)
    marker = training.publish(stage, scratch / "step-001", engine, expected["identity"],
                              zero_sha, ("TRACES.jsonl", "UPDATE.json"))
    synchronize(torch)
    published = time.monotonic()
    checks = {key: marker[key] == expected[key] for key in DIGESTS}
    checks.update({name: marker["artifact_sha256"][name] == expected["artifact_sha256"][name]
                   for name in ("TRACES.jsonl", "UPDATE.json")})
    checks["step"] = marker["step"] == 1
    checks["accounting"] = (result["optimizer_calls"] == result["scheduler_calls"] == 1 and
                            result["sequence_denominator"] == result["backward_calls"] == len(raw) and
                            engine.backend.accounting.get("extra_forward_sequences") == 256)
    update_seconds = updated - ready
    replay_seconds = published - started
    devices = []
    for device in range(2):
        props = torch.cuda.get_device_properties(device)
        devices.append(dict(index=device, name=props.name, uuid=str(getattr(props, "uuid", "")),
                            total_memory=props.total_memory,
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
                            peak_reserved_bytes=torch.cuda.max_memory_reserved(device)))
    return dict(status="PASS" if all(checks.values()) else "MISMATCH", mode=mode,
                cell=cell, source_step_000_commit_sha256=zero_sha,
                source_step_001_commit_sha256=training.sha(one / "COMMIT.json"),
                source_raw_sha256=expected["artifact_sha256"]["RAW.jsonl"], rows=len(raw),
                sampled_tokens=sum(row["completion_token_count"] for row in raw), checks=checks,
                expected={key: expected[key] for key in DIGESTS}, observed={key: marker[key] for key in DIGESTS},
                observed_artifacts=marker["artifact_sha256"], expected_artifacts={name:expected["artifact_sha256"][name]
                                for name in marker["artifact_sha256"]},
                seconds=dict(input_and_model_restore=ready-started, update=update_seconds,
                             trace_and_checkpoint_publish=published-updated, full_replay=replay_seconds),
                allocated_gpu_seconds=dict(update=2*update_seconds, full_replay=2*replay_seconds),
                torch_version=str(torch.__version__), cuda_version=torch.version.cuda,
                devices=devices, visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                slurm_job=os.environ.get("SLURM_JOB_ID"), native_accounting=engine.backend.accounting)


def run_benchmark(run, cell, mode, out):
    out = out.resolve()
    if out.exists() or out.is_relative_to(run / "paths"):
        raise ValueError("Select an unused result path outside the scientific checkpoints")
    out.parent.mkdir(parents=True, exist_ok=True)
    results = {}
    modes = MODES if mode == "both" else (mode,)
    with tempfile.TemporaryDirectory(prefix=".srrm-update-benchmark-", dir=out.parent) as temp:
        for item in modes:
            scratch = Path(temp) / item
            scratch.mkdir()
            print(f"Replaying {cell} in {item} mode", flush=True)
            cmd = [sys.executable, "-m", "sr_rule_speed.train_benchmark",
                   "--run", str(run), "--cell", cell, "--mode", item, "--scratch", str(scratch)]
            started = time.monotonic()
            process = subprocess.run(cmd)
            elapsed = time.monotonic() - started
            record = scratch / "result.json"
            result = training.load_json(record) if record.is_file() else dict(status="ERROR", exit_code=process.returncode)
            result["process_wall_seconds"] = elapsed
            results[item] = result
            if process.returncode and result["status"] == "ERROR":
                break
    parity = all(r["status"] == "PASS" for r in results.values())
    source = Path(__file__).with_name("train.py")
    engine_file = Path(training.__file__).with_name("training_backend.py")
    receipt = dict(status="FALLBACK", profile="baseline", eligible=False,
                   run=str(run), cell=cell, design_sha256=training.sha(run / "DESIGN_FREEZE.json"),
                   source_sha256=training.sha(source),
                   feature_sha256=training.sha(source), benchmark_sha256=training.sha(Path(__file__)),
                   baseline_sha256=training.sha(engine_file),
                   baseline_backend_sha256=training.sha(engine_file.with_name("backend.py")),
                   baseline="frozen per-row reference swap", speedup=None, speedups={},
                   timing_scope="dual-GPU replay of persisted rollout through durable checkpoint; sampling excluded",
                   gpu_seconds_definition="two allocated GPUs multiplied by synchronized wall seconds; not SM-active time",
                   modes=results)
    if set(results) == set(MODES) and all("seconds" in result for result in results.values()):
        baseline, fast = (results[name] for name in MODES)
        same_cards = (
            [(d["index"], d["name"], d["uuid"]) for d in baseline["devices"]] ==
            [(d["index"], d["name"], d["uuid"]) for d in fast["devices"]])
        same_inputs = baseline["source_step_001_commit_sha256"] == fast["source_step_001_commit_sha256"]
        ratios = {k: baseline["seconds"][k] / fast["seconds"][k] for k in ("update", "full_replay")}
        gain = all(ratio > 1.0 for ratio in ratios.values())
        receipt.update(same_cards=same_cards, same_inputs=same_inputs, exact_parity=parity,
                       speedup=ratios["full_replay"], speedups=ratios,
                       timings={name:r["seconds"] for name,r in results.items()},
                       allocated_gpu_seconds_saved={k: baseline["allocated_gpu_seconds"][k] -
                                                    fast["allocated_gpu_seconds"][k] for k in ratios})
        if same_cards and same_inputs and parity and gain:
            receipt.update(status="PASS", profile="single_reference", eligible=True)
    training.write_json(out, receipt)
    print(json.dumps(dict(status=receipt["status"], out=str(out), speedup=receipt["speedup"])), flush=True)
    return 0 if receipt["eligible"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--cell", required=True, help="e.g. A_TIES/b0/r1/ALIGN")
    parser.add_argument("--mode", choices=(*MODES, "both"), default="both")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--scratch", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    run = args.run.resolve(strict=True)
    if args.scratch:
        if args.mode == "both" or args.out:
            parser.error("Internal worker requires a single mode and its scratch directory")
        try:
            result = replay(run, args.cell, args.mode, args.scratch)
        except Exception as error:
            traceback.print_exc()
            result = dict(status="ERROR", error_type=type(error).__name__, error=str(error))
        training.write_json(args.scratch / "result.json", result)
        return 0 if result["status"] == "PASS" else 1
    if not args.out:
        parser.error("--out is required")
    return run_benchmark(run, args.cell, args.mode, args.out)


if __name__ == "__main__":
    sys.exit(main())
