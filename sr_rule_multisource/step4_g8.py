"""Frozen original D3-C G8. Match the archived START on each native batch."""

from __future__ import annotations

import argparse
import fcntl
import os
import time
from pathlib import Path

from sr_rule_mechanism.runtime.training import (
    Engine,
    load_json,
    object_sha,
    read_rows,
    require,
    sha,
    write_json,
)

from . import dev96, dev96_start, step4
from . import pilot_run as pilot

OUT = Path("g8run")
KIT = Path("g8kit").resolve()
ARMS = ("ONE_4", "BI_4")


def check_batch(row, batch, arm, identity):
    step4.validate_batch(row, batch, identity["policies"][arm], identity["reference"])
    hashes = set()
    for r in batch:
        rt = r["input_routing"]
        require(
            r["model_identity"]["dtype"] == "float32"
            and r["model_identity"]["step"] == (0 if arm == "START" else 4)
            and rt["input_tensor_hash"] == r["prompt_tensor_hash"]
            and rt["chat_template_kwargs"] == {"enable_thinking": False}
            and rt["source_image_sha256"] == row["image_sha256"]
            and rt["image_token_count"] == 759
            and rt["image_grid_thw"] == [[1, 46, 66]]
            and rt["same_assistant_message"]
            and rt["input_float_dtype"] == "float32",
            "Changed generation settings",
        )
        fields = (
            "input_tensor_hash",
            "input_ids_sha256",
            "native_input_tensor_hashes",
            "processed_pixel_sha256",
            "processor_hash",
            "chat_template_hash",
            "assistant_prefill_token_ids",
            "image_grid_thw",
        )
        require(all(rt[k] for k in fields), "Incomplete routing")
        hashes.add(object_sha([rt[k] for k in fields]))
    require(len(hashes) == 1, "Multiple inputs in G8")
    return hashes.pop()


def score_batch(row, batch, rec, arm, digest):
    out = []
    for j, raw in enumerate(batch):
        s = dev96.assess(row, raw, rec)
        s.update(
            arm=arm,
            draw=j,
            input_digest=digest,
            group_seed=s["seed"],
            C_present=s["evidence_C_present"],
            C_complete=s["evidence_C_complete"],
            full_text=raw["full_text"],
            raw_file=rec["file"],
        )
        out.append(s)
    return out


def register(jobs, prior, registration, g8):
    import bridge

    data = g8.panel()
    require(sha(KIT / "bridge.py") == sha(bridge.__file__), "Adapter mismatch")
    baseline = []
    past = [s for s in read_rows(dev96_start.OUT / "draws.jsonl") if s["condition"] == "DEV_D3"]
    require(len(past) == 256, "Incomplete prior G8")
    for i, row in enumerate(jobs):
        src = data[row["key"]]
        require(dict(src, condition="DEV_D3", group_seed=src["seeds"][0]) == row, "Panel mismatch")
        p = bridge.public(src, KIT / "inputs")
        require(
            sha(Path(p["image_path"])) == row["image_sha256"] and p["assistant_prefill"] == "{",
            "Different pixel source",
        )
        batch, rec = pilot.trajectory(dev96_start.OUT, "START", i + 32, row, prior)
        digest = check_batch(row, batch, "START", prior)
        vals = score_batch(row, batch, rec, "START", digest)
        for a, b in zip(past[i * 8 : (i + 1) * 8], vals, strict=True):
            require(all(b[k] == v for k, v in a.items()), "START score drift")
        baseline.extend(vals)
    verified = g8.summarize(baseline)
    policies = prior["policies"].copy()
    commits = {}
    for arm in step4.ARMS:
        root = step4.DEST / arm
        marker, commit = step4.chain(
            root, dict(registration, arm=arm, run_id=f"B3-v2/step4/b0/{arm}")
        )
        require(
            len(marker) == 4 and load_json(root / "RESTORED.json")["commit"] == commit,
            "Missing verified step 4",
        )
        policies[arm + "_4"] = marker[-1]["policy_sha256"]
        commits[arm + "_4"] = commit
    require(len(set(policies.values())) == 3, "Duplicate policies")
    dev96.stable(OUT / "start256.jsonl", baseline, True)
    dev96.stable(OUT / "verified_start.json", verified)
    ident = dict(
        policies=policies,
        reference=prior["reference"],
        commits=commits,
        recipe=step4.RECIPE,
        seed=pilot.SEED,
        schedule=object_sha(jobs),
        code=sha(__file__),
        prior=object_sha(prior),
        kit=sha(KIT / "g8.py"),
        inputs=[s["input_digest"] for s in baseline[::8]],
        baseline=sha(OUT / "start256.jsonl"),
        registration=object_sha(registration),
    )
    dev96.stable(OUT / "identity.json", ident)
    print("Registered", verified["panels"]["all"]["counts"])


def generate(arm, shard, jobs, identity):
    import torch

    require(
        torch.cuda.device_count() == 1
        and torch.cuda.get_device_name() == "NVIDIA A100-SXM4-80GB"
        and torch.cuda.mem_get_info()[0] >= 74 * 1024**3,
        "Need idle A100",
    )
    tag = f"{arm}-{shard}"
    with (OUT / f".{tag}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        t = time.monotonic()
        root = step4.DEST / arm.split("_")[0] / "step-004"
        marker = load_json(root / "COMMIT.json")
        require(
            sha(root / "COMMIT.json") == identity["commits"][arm]
            and sha(root / "state.pt") == marker["state_sha256"],
            "Checkpoint changed",
        )
        bundle, bindings, _, policies = pilot.assets(
            Path("direct").resolve(), Path("model").resolve(), start_only=True
        )
        require(policies["START"] == identity["policies"]["START"], "Wrong parent")
        engine = Engine(
            bundle, bindings, "b0", OUT / "workers" / tag, pilot.SEED, "B3-v2/G8/" + tag
        )
        state = torch.load(root / "state.pt", map_location="cpu", weights_only=True)
        require(
            state["step"] == 4
            and state["parent"] == "b0"
            and state["run_id"] == marker["identity"]["run_id"],
            "Wrong endpoint",
        )
        engine.load_policy(state["policy"], source_step=4)
        pilot.compare_bits(state["policy"], engine.parameters)
        del state
        engine.runtime.identity.update(experiment_id="B3-v2-G8", arm=arm)
        require(engine.backend.policy_sha256 == identity["policies"][arm], "Wrong policy")
        print("loaded", tag)
        for i in range(shard, 32, 2):
            row = jobs[i]
            batch, rec = pilot.trajectory(OUT, arm, i, row, identity, engine, step4.KIT)
            require(
                check_batch(row, batch, arm, identity) == identity["inputs"][i],
                "G8 input differs from START",
            )
            print(i, round(rec["seconds"], 2))
        require(
            not engine.step
            and not engine.optimizer.state
            and engine.backend.policy_sha256 == identity["policies"][arm],
            "Unexpected update",
        )
        if not (OUT / f"{tag}.json").exists():
            write_json(
                OUT / f"{tag}.json",
                dict(
                    seconds=time.monotonic() - t,
                    peak=torch.cuda.max_memory_allocated(),
                    device=torch.cuda.get_device_name(),
                    gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                    completed=time.time(),
                    run=object_sha(identity),
                ),
            )


def collect(jobs, identity, g8):
    scores = read_rows(OUT / "start256.jsonl")
    for arm in ARMS:
        for shard in range(2):
            require(
                load_json(OUT / f"{arm}-{shard}.json")["run"] == object_sha(identity),
                "Missing or stale shard",
            )
        vals = []
        for i, row in enumerate(jobs):
            batch, rec = pilot.trajectory(OUT, arm, i, row, identity)
            digest = check_batch(row, batch, arm, identity)
            require(digest == identity["inputs"][i], "G8 input mismatch")
            vals.extend(score_batch(row, batch, rec, arm, digest))
        dev96.stable(OUT / (arm.split("_")[0].lower() + "256.jsonl"), vals, True)
        scores.extend(vals)
    result = g8.summarize(scores)
    dev96.stable(OUT / "scores768.jsonl", scores, True)
    dev96.stable(OUT / "paired.json", result)
    print(result["panels"]["all"]["counts"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("verify", "generate", "collect"))
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--shard", type=int, choices=(0, 1))
    args = ap.parse_args()
    dev96.validate_deps(False)
    require(
        sha(KIT / "g8.py") == "6f3602b40a1d1f41735adfe7591f2f0f69e7e2e7992828d7942124aa3905486b",
        "Changed analysis",
    )
    import g8

    require(Path(g8.__file__).resolve() == KIT / "g8.py", "Wrong evaluator")
    prior = load_json(dev96_start.OUT / "identity.json")
    registration = load_json(step4.DEST / "registration.json")
    full, first = dev96_start.panel(step4.KIT)
    jobs = full[32:64]
    require(
        object_sha([full, first]) == prior["schedule"]
        and prior["code"] == sha(dev96_start.__file__)
        and prior["scorer"] == sha(dev96.__file__)
        and registration["code"] == sha(step4.__file__)
        and prior["policies"] == registration["policies"]
        and prior["reference"] == registration["reference"]
        and prior["recipe"] == step4.RECIPE
        and prior["seed"] == pilot.SEED,
        "Changed baseline",
    )
    OUT.mkdir(exist_ok=True)
    if args.action == "verify":
        register(jobs, prior, registration, g8)
        return
    ident = load_json(OUT / "identity.json")
    require(
        ident["code"] == sha(__file__)
        and ident["prior"] == object_sha(prior)
        and ident["schedule"] == object_sha(jobs)
        and ident["registration"] == object_sha(registration)
        and ident["baseline"] == sha(OUT / "start256.jsonl"),
        "Changed run",
    )
    if args.action == "generate":
        require(args.arm and args.shard is not None, "Specify worker")
        generate(args.arm, args.shard, jobs, ident)
    else:
        collect(jobs, ident, g8)


if __name__ == "__main__":
    main()
