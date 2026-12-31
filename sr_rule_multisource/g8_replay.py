"""Frozen b0 START on the 12 original D3-T training batches. No policy update."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import time
from collections import Counter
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

from . import dev96, dev96_start, dev96_train, pilot_run, step4, step4_g8

OUT = Path("g8run/replay")


def panel(kit):
    require(sha(kit / "data/train.jsonl") == dev96_start.TRAIN_SHA, "Changed training material")
    rows = [
        r
        for group in step4.plan(kit).values()
        for r in group
        if r["authority"] == "T" and r["variant"] == "D3"
    ]
    require(
        [r["step"] for r in rows] == [i for i in range(1, 5) for _ in range(3)],
        "Changed T schedule",
    )
    return rows


def audit(rows, reward):
    """Count lost rewards and exact evidence-series names without repairing responses."""
    misses = [s for s in rows if s["target"] and not s[reward]]
    series = [
        [c.get("series") for c in r["evidence"] if isinstance(c, dict)]
        if isinstance(r["evidence"], list)
        else []
        for r in misses
    ]
    return dict(
        n=len(rows),
        hits=sum(s["target"] for s in rows),
        rewarded=sum(s[reward] for s in rows),
        lost=len(misses),
        reasons=Counter(s["diagnostic"] for s in misses),
        series=Counter(str(x) for cells in series for x in cells),
        ReportT_answers=sum("ReportT" in cells for cells in series),
        ReportT_only=sum(bool(cells) and all(x == "ReportT" for x in cells) for cells in series),
    )


def paired(row, start, train):
    """Compare draws inside the same slot. Training outputs precede that step's update."""
    group = dict(
        key=row["key"],
        root_id=row["root_id"],
        step=row["step"],
        slot=row["slot"],
        order=row["order"],
        reused=row["step"] == 1,
        group_seed=row["group_seed"],
        policy_keep={arm: row["policy_keep"][arm] for arm in step4.ARMS},
    )
    for arm in ("START", *step4.ARMS):
        draws = (
            start
            if arm == "START"
            else sorted(
                [s for s in train if s["key"] == row["key"] and s["arm"] == arm],
                key=lambda s: s["draw"],
            )
        )
        require([s["draw"] for s in draws] == list(range(8)), "Missing or duplicate draw")
        for s, b in zip(draws, start, strict=True):
            require(
                s["arm"] == arm
                and all(
                    s[k] == group[k]
                    for k in ("key", "root_id", "step", "slot", "order", "group_seed")
                )
                and s["prompt_tensor_hash"] == b["prompt_tensor_hash"]
                and s["seed"] == group["group_seed"],
                "Unmatched training input or seed",
            )
            if group["reused"]:
                require(
                    all(
                        s[k] == b[k]
                        for k in (
                            "full_text",
                            "trajectory_sha256",
                            "source",
                            "target",
                            "J_train",
                            "J_eval",
                        )
                    ),
                    "Changed first batch",
                )
        group[arm] = dict(
            hits=sum(s["target"] for s in draws),
            J=sum(s["J_train"] for s in draws),
            sources=Counter(s["source"] for s in draws),
            gain=sum(
                bool(s["target"] and not b["target"]) for s, b in zip(draws, start, strict=True)
            ),
            loss=sum(
                bool(b["target"] and not s["target"]) for s, b in zip(draws, start, strict=True)
            ),
        )
    return group


def historical(jobs):
    data = {}
    summary = {}
    for name, n, reward in (("draws", 96, "J_train"), ("dev", 32, "J_eval")):
        rows = [
            s
            for s in read_rows(dev96_train.OUT / (name + ".jsonl"))
            if s["authority"] == "T" and s["variant"] == "D3"
        ]
        data[name] = rows
        summary[name] = {}
        for arm in step4.ARMS:
            subset = [s for s in rows if s["arm"] == arm]
            require(
                len(subset) == len({(s["key"], s["draw"]) for s in subset}) == n, "Bad T coverage"
            )
            summary[name][arm] = audit(subset, reward)
    inputs = []
    for row in jobs:
        batch = [s for s in data["draws"] if s["key"] == row["key"]]
        require(
            len(batch) == 16
            and all(s["group_seed"] == s["seed"] == row["group_seed"] for s in batch)
            and len({s["prompt_tensor_hash"] for s in batch}) == 1,
            "Unmatched T input",
        )
        inputs.append(batch[0]["prompt_tensor_hash"])
    return data, inputs, summary


def generate(jobs, identity):
    import torch

    require(
        torch.cuda.device_count() == 1
        and torch.cuda.get_device_name() == "NVIDIA A100-SXM4-80GB"
        and torch.cuda.mem_get_info()[0] >= 74 * 1024**3,
        "Need one free A100",
    )
    with (OUT / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        t = time.monotonic()
        bundle, bindings, states, policies = pilot_run.assets(
            Path("direct").resolve(), Path("model").resolve(), start_only=True
        )
        require(
            policies == identity["policies"]
            and bindings["starts"]["b0"]["reference_sha256"] == identity["reference"],
            "Wrong START",
        )
        engine = Engine(bundle, bindings, "b0", OUT / "worker", pilot_run.SEED, "B3-v2/G8/START-T")
        state = torch.load(states["START"], map_location="cpu", weights_only=True)
        pilot_run.compare_bits(state["policy"], engine.parameters)
        del state
        engine.runtime.identity.update(experiment_id="B3-v2", arm="START", step=0)
        require(engine.backend.policy_sha256 == policies["START"], "Wrong loaded START")
        for i, row in enumerate(jobs[3:]):
            batch, rec = pilot_run.trajectory(OUT, "START", i, row, identity, engine, step4.KIT)
            step4_g8.check_batch(row, batch, "START", identity)
            require(batch[0]["prompt_tensor_hash"] == identity["inputs"][i + 3], "Input drift")
            print(i, round(rec["seconds"], 2), flush=True)
        require(
            not engine.step
            and not engine.optimizer.state
            and engine.backend.policy_sha256 == policies["START"],
            "Unexpected update",
        )
        if not (OUT / "worker.json").exists():
            write_json(
                OUT / "worker.json",
                dict(
                    run=object_sha(identity),
                    seconds=time.monotonic() - t,
                    peak=torch.cuda.max_memory_allocated(),
                    gpu=os.environ["CUDA_VISIBLE_DEVICES"],
                    device=torch.cuda.get_device_name(),
                    completed=time.time(),
                ),
            )


def compare(jobs, identity, initial, train):
    scores, groups = [], []
    for i, row in enumerate(jobs):
        root, idx, ident = (
            (step4.INITIAL, row["slot"], initial) if i < 3 else (OUT, i - 3, identity)
        )
        raw, rec = pilot_run.trajectory(root, "START", idx, row, ident)
        digest = step4_g8.check_batch(row, raw, "START", identity)
        require(raw[0]["prompt_tensor_hash"] == identity["inputs"][i], "Changed T input")
        draws = step4_g8.score_batch(row, raw, rec, "START", digest)
        for s in draws:
            s.update(
                step=row["step"], slot=row["slot"], reused=i < 3, raw_file=str(root / rec["file"])
            )
        scores.extend(draws)
        groups.append(paired(row, draws, train))
    return scores, groups


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("verify", "generate", "collect"))
    action = parser.parse_args().action
    os.umask(0o077)
    OUT.mkdir(parents=True, exist_ok=True)
    dev96.validate_deps(False)
    dev96_train.check_kit()
    initial = load_json(step4.INITIAL / "identity.json")
    reg = load_json(step4.DEST / "registration.json")
    require(
        reg["pilot"]["local_start"] == object_sha(initial)
        and reg["policies"] == initial["policies"]
        and reg["recipe"] == step4.RECIPE
        and reg["code"] == sha(step4.__file__),
        "Changed START identity",
    )
    jobs = panel(step4.KIT)
    data, inputs, audits = historical(jobs)
    identity = dict(
        policies=reg["policies"],
        reference=reg["reference"],
        recipe=step4.RECIPE,
        protocol="START-G8-D3-T-train9-reuse3",
        schedule=object_sha(jobs),
        inputs=inputs,
        seed=pilot_run.SEED,
        initial=object_sha(initial),
        audit=object_sha(data),
        code=sha(__file__),
        worker=sha(step4_g8.__file__),
        scorer=sha(dev96.__file__),
    )
    if action == "verify":
        compare(jobs[:3], identity, initial, data["draws"])
        dev96.stable(OUT / "audit.json", audits)
        dev96.stable(OUT / "identity.json", identity)
        print(json.dumps(audits))
        return
    require(identity == load_json(OUT / "identity.json"), "Changed T replay registration")
    if action == "generate":
        generate(jobs, identity)
        return
    require(
        load_json(OUT / "worker.json")["run"] == object_sha(identity), "Missing T worker receipt"
    )
    scores, groups = compare(jobs, identity, initial, data["draws"])
    summary = {
        arm: {k: sum(g[arm][k] for g in groups) for k in ("hits", "J", "gain", "loss")}
        for arm in ("START", *step4.ARMS)
    }
    dev96.stable(OUT / "start96.jsonl", scores, True)
    dev96.stable(OUT / "matched.jsonl", groups, True)
    dev96.stable(OUT / "summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
