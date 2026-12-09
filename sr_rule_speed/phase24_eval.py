"""Evaluate one disjoint AUTH_MAIN root shard with the frozen step-24 policy."""
import argparse
import json
import os
from pathlib import Path
import time

from sr_rule_mechanism.runtime import evaluation, queue
from sr_rule_mechanism.runtime.evaluation_panels import encode, sha
from sr_rule_speed import activation, eval_batch
from sr_rule_speed.phase8_results import ARMS, PARENTS


SHARDS = 8
ROOTS_PER_SHARD = 32


def shard_requests(design, shard):
    if shard not in range(SHARDS):
        raise ValueError("Unknown AUTH_MAIN shard")
    rows = [r for r in evaluation.read_rows(design / "requests.jsonl")
            if r["task"] == "A_TIES" and r["panel"] == "AUTH_MAIN"]
    roots = sorted({r["root_id"] for r in rows})
    if len(roots) != SHARDS * ROOTS_PER_SHARD:
        raise ValueError("Incomplete AUTH_MAIN design")
    selected = set(roots[shard * ROOTS_PER_SHARD:(shard + 1) * ROOTS_PER_SHARD])
    local = [r for r in rows if r["root_id"] in selected]
    requests = {r["request_key"]: r for r in local}
    expected = {(rid, view, draw) for rid in selected for view in ("chart", "list") for draw in range(4)}
    if (len(requests) != len(local) or len(requests) != len(expected)
            or {(r["root_id"], r["view"], r["draw"]) for r in local} != expected):
        raise ValueError("Incomplete or duplicate AUTH_MAIN requests")
    return requests


def shard_folder(run, parent, arm, shard):
    if parent not in PARENTS or arm not in ARMS or shard not in range(SHARDS):
        raise ValueError("Unregistered stage-24 shard")
    return run / "phase24/main/A_TIES" / parent / "r1" / arm / f"shard-{shard:02d}"


def generate(run, freeze, folder, design, identity, policy_hash, checkpoint, requests, seen):
    from sr_rule_mechanism.runtime import scorer
    from sr_rule_mechanism.runtime.training import validate_raw
    from sr_rule_mechanism.runtime.training_backend import Engine
    import torch

    roots = {r["root_id"] for r in requests.values()}
    cases = {(row["root_id"], row["view"]): row["materialized"]
             for row in evaluation.read_rows(design / "cases.jsonl") if row["root_id"] in roots}
    parent, arm = identity["parent"], identity["arm"]
    cell = f"A_TIES/{parent}/r1/{arm}"
    bundle = Path(freeze["bundle"])
    engine = Engine(bundle, activation.read(run / "resolved_bindings.json"), parent, folder,
                    2026120791, "EVAL/" + cell + "/24")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    engine.load_policy(state["policy"])
    del state
    engine.runtime.identity.update(step=24, arm=arm)
    if engine.backend.policy_sha256 != policy_hash:
        raise ValueError("Evaluation policy differs from step-24 checkpoint")

    # The existing pinned dispatcher batches siblings only on a measured device.
    # Set the same process-local context its frozen evaluation wrapper normally opens.
    session = eval_batch._Session(eval_batch._ENABLED) if eval_batch._ENABLED is not None else None
    if session is not None:
        session.prime(identity, requests, seen)
    token = eval_batch._CURRENT.set(session)
    try:
        with (folder / f"attempt-{time.time_ns()}.jsonl").open("x") as stream:
            for key, req in requests.items():
                if key in seen:
                    continue
                case = cases[req["root_id"], req["view"]]
                public = {k: case[k] for k in ("prompt", "assistant_prefill", "image_file", "image_sha256")}
                rid = "EVAL/" + cell + "/24/" + key
                raw = engine.sample(dict(public, request_id=rid), design, req["seed"])
                validate_raw(raw)
                if (raw["policy_sha256"] != policy_hash or raw["request_id"] != rid
                        or raw["seed"] != req["seed"]):
                    raise ValueError("Returned draw differs from frozen scientific request")
                score = scorer.score_response(raw["full_text"], case["private_case"], raw["finish_reason"],
                                              bundle=bundle)
                stream.write(encode(dict(endpoint=identity, request=req, raw=raw, score=score)) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
    finally:
        eval_batch._CURRENT.reset(token)


def execute(run, parent, arm, shard):
    run = Path(run).resolve()
    folder = shard_folder(run, parent, arm, shard)
    freeze = activation.verify_run(run)
    design = run / "evaluation/freeze"
    manifest = activation.read(design / "FREEZE.json")
    if manifest != freeze["evaluation_manifest"] or any(
            sha(design / name) != digest for name, digest in manifest["files"].items()):
        raise ValueError("Independent evaluation design changed")
    requests = shard_requests(design, shard)
    ckpt = run / "paths/A_TIES" / parent / "r1" / arm / "step-024"
    marker = activation.read(ckpt / "COMMIT.json")
    checkpoint = ckpt / "state.pt"
    identity = dict(task="A_TIES", parent=parent, arm=arm, replicate=1)
    if (marker["step"] != 24 or any(marker["identity"][k] != v for k, v in identity.items())
            or sha(checkpoint) != marker["state_sha256"]):
        raise ValueError("Wrong step-24 checkpoint")
    identity.update(step=24, state_binding=marker["state_sha256"], design_sha256=sha(design / "FREEZE.json"))

    with queue.take_lock(folder / ".writer.lock", blocking=True):
        seen = evaluation._durable_rows(folder, identity, requests)
        if seen != requests.keys():
            profile = activation.requested_benchmark(run, "EXACT_PROFILE_REQUEST.json",
                                                     "exact_profile", "maybe_profile")
            activation.activate("eval", run, freeze, exact_profile=profile)
            generate(run, freeze, folder, design, identity, marker["policy_sha256"], checkpoint, requests, seen)
            if evaluation._durable_rows(folder, identity, requests) != requests.keys():
                raise ValueError("Incomplete AUTH_MAIN shard")
        result = dict(endpoint=identity, panel="AUTH_MAIN", shard=shard, count=len(requests),
                      attempts={p.name: sha(p) for p in sorted(folder.glob("attempt-*.jsonl"))})
        queue.write_json(folder / "RECEIPT.json", result, freeze=True)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--parent", choices=PARENTS, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--shard", type=int, choices=range(SHARDS), required=True)
    args = parser.parse_args()
    print(json.dumps(execute(args.run, args.parent, args.arm, args.shard)))
