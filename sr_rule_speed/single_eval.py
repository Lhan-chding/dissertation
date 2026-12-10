"""Reuse completed AUTH_MAIN attempts in the frozen, full single-seed endpoints."""
import argparse
import errno
import hashlib
import json
import os
from pathlib import Path

from sr_rule_mechanism.runtime import evaluation, queue
from sr_rule_mechanism.runtime.evaluation_panels import encode, sha
from sr_rule_speed import activation
from sr_rule_speed.phase8_results import ARMS, PARENTS
from sr_rule_speed.phase24_eval import SHARDS, shard_folder, shard_requests


def records(path, allowed, identity, policy_hash):
    """Read complete original rows. A killed writer can leave one final fragment."""
    with path.open("rb") as source:
        for line in source:
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            req = row["request"]
            key = req["request_key"]
            raw = row["raw"]
            rid = f"EVAL/A_TIES/{identity['parent']}/r1/{identity['arm']}/24/{key}"
            if (allowed.get(key) != req or row["endpoint"] != identity or raw["request_id"] != rid
                    or raw["seed"] != req["seed"] or raw["policy_sha256"] != policy_hash):
                raise ValueError(f"Invalid frozen evaluation row {key} at {path}")
            signature = hashlib.sha256(encode([raw["tokens"], raw["finish_reason"],
                                              raw["full_text"], row["score"]]).encode()).digest()
            yield key, signature, line


def import_attempt(source, target, digest, expected, identity, policy_hash, seen, in_shard):
    if sha(source) != digest:
        raise ValueError(f"Changed phase-24 attempt {source}")
    missing = set()
    row_count = 0
    for key, signature, _ in records(source, expected, identity, policy_hash):
        if key in in_shard or (key in seen and seen[key] != signature):
            raise ValueError(f"Conflicting evaluation answer {key}")
        in_shard.add(key)
        row_count += 1
        if key not in seen:
            missing.add(key)
            seen[key] = signature
    if not missing:
        return
    if target.exists() or target.is_symlink():
        raise ValueError(f"Conflicting import destination {target}")
    # The deployed design writes both directories to the same private HDD.
    if len(missing) == row_count:
        try:
            os.link(source, target)
        except OSError as exc:
            if exc.errno != errno.EXDEV:
                raise
            target.symlink_to(source.resolve())
        return
    # An older endpoint attempt may cover just part of this shard. Publish
    # only the remaining rows, atomically, preserving their original bytes.
    tmp = target.with_suffix(".importing")
    try:
        with tmp.open("wb") as output:
            for key, _, line in records(source, expected, identity, policy_hash):
                if key in missing:
                    output.write(line)
            output.flush()
            os.fsync(output.fileno())
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def import_endpoint(run, parent, arm, shards, design_sha):
    cell = f"A_TIES/{parent}/r1/{arm}"
    job = f"evaluate/{cell}/24"
    target = run / "evaluation" / cell / "24"
    marker = activation.read(run / "paths" / cell / "step-024/COMMIT.json")
    identity = dict(task="A_TIES", parent=parent, replicate=1, arm=arm)
    if marker["step"] != 24 or any(marker["identity"][k] != v for k, v in identity.items()):
        raise ValueError(f"Wrong training checkpoint for {cell}")
    identity.update(step=24, state_binding=marker["state_sha256"], design_sha256=design_sha)
    policy = marker["policy_sha256"]
    allowed = {r["request_key"]: r for r in evaluation.request_subset(run/"evaluation/freeze", "A_TIES", 24, arm)}
    with queue.take_lock(run/"queue/locks"/queue.key(job), blocking=True):
        target.mkdir(parents=True, exist_ok=True)
        seen = {}
        for path in sorted(target.glob("attempt-*.jsonl")):
            for key, signature, _ in records(path, allowed, identity, policy):
                if key in seen:
                    raise ValueError(f"Duplicate original evaluation answer {key}")
                seen[key] = signature
        for shard, expected in enumerate(shards):
            folder = shard_folder(run, parent, arm, shard)
            receipt = folder / "RECEIPT.json"
            shard_id = f"main24/{cell}/{shard:02d}"
            done = activation.read(run/"queue/done"/queue.key(shard_id))
            info = activation.read(receipt)
            if (done["id"] != shard_id or Path(done["receipt"]) != receipt or done["sha256"] != sha(receipt)
                    or info["endpoint"] != identity or info["panel"] != "AUTH_MAIN" or info["shard"] != shard
                    or info["count"] != len(expected) or any(allowed.get(k) != v for k, v in expected.items())):
                raise ValueError(f"Invalid frozen shard {folder}")
            recorded = set()
            for name, digest in info["attempts"].items():
                if Path(name).name != name or not name.startswith("attempt-") or not name.endswith(".jsonl"):
                    raise ValueError(f"Unexpected attempt name in {receipt}")
                destination = target / f"attempt-main24-{shard:02d}-{name}"
                import_attempt(folder/name, destination, digest, expected, identity, policy, seen, recorded)
            if recorded != expected.keys():
                raise ValueError(f"Incomplete shard at {folder}")
    return sum(len(shard) for shard in shards)


def prepare(run):
    run = Path(run).resolve()
    freeze = activation.verify_run(run)
    stage = run / "phase24/COMPLETE.json"
    if activation.read(stage)["status"] != "COMPLETE":
        raise ValueError("Missing step-24 completion")
    design = run / "evaluation/freeze"
    manifest = activation.read(design/"FREEZE.json")
    if (manifest != freeze["evaluation_manifest"]
            or sha(design/"requests.jsonl") != manifest["files"]["requests.jsonl"]):
        raise ValueError("Evaluation design differs from freeze")
    design_sha = sha(design/"FREEZE.json")
    shards = [shard_requests(design, i) for i in range(SHARDS)]
    counts = {f"{p}/{a}": import_endpoint(run, p, a, shards, design_sha) for p in PARENTS for a in ARMS}
    result = dict(status="COMPLETE", phase24_sha256=sha(stage), evaluation_design_sha256=design_sha,
                  rows_by_endpoint=counts, total_rows=sum(counts.values()))
    queue.write_json(run/"single_seed/MAIN_REUSE.json", result, freeze=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    print(encode(prepare(parser.parse_args().run)))
