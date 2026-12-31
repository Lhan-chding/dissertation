"""Secondary frozen START support measurements. No training or selection of templates."""

from __future__ import annotations

import argparse
import fcntl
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

from . import dev96, pilot_run, step4

OUT = Path("dev96/start")
TRAIN_SHA = "1fbb5962d768714536b189f74fc6485c3f6770cb24e0fe2eddd8c9fdcf42438e"


def panel(kit):
    import bridge

    require(
        Path(bridge.__file__).resolve() == kit / "bridge.py"
        and sha(kit / "bridge.py")
        == "0fc6a33c8bafbb66043a062b4035c221e08abc98d8aa301d7f247fe14d568b34",
        "Wrong adapter",
    )
    require(
        sha(kit / "data/dev_pair.jsonl") == dev96.PAIR_SHA
        and sha(kit / "data/train.jsonl") == TRAIN_SHA
        and sha(kit / "data/dev.jsonl")
        == "e68b96ad708341587575972d95828f749564a3998989105dbe5b6279cc137e62",
        "Changed inputs",
    )
    jobs = []
    for p in ("dev_pair", "dev"):
        for r in read_rows(kit / f"data/{p}.jsonl"):
            if r["authority"] == "C":
                jobs.append(dict(r, group_seed=r["seeds"][0], condition="DEV_" + r["variant"]))
    require(len(jobs) == 64 and len({r["root_id"] for r in jobs}) == 32, "Bad DEV coverage")
    for a, b in zip(jobs[:32], jobs[32:], strict=True):
        require(
            all(a[k] == b[k] for k in ("root_id", "group_seed", "image_sha256"))
            and a["private"]["query"] == b["private"]["query"]
            and all(a["private"]["values"][k] == b["private"]["values"][k] for k in "CR"),
            "Unmatched G8",
        )
    train = [
        r
        for rows in step4.plan(kit).values()
        for r in rows
        if r["authority"] == "C" and r["variant"] == "D3"
    ]
    require(Counter(r["step"] for r in train) == {1: 3, 2: 3, 3: 3, 4: 3}, "Bad training slots")
    return jobs + train[3:], train[:3]


def summarize(scores):
    require(len(scores) == 8 and [s["draw"] for s in scores] == list(range(8)), "Invalid G8")
    hits = sum(s["target"] for s in scores)
    j = sum(s["J_train"] for s in scores)
    return dict(
        hits=hits,
        J=j,
        mixed=int(0 < j < 8),
        F=8 * sum(s["J_train"] * s["target"] for s in scores) - j * hits,
        evidence=sum(s["evidence_C_complete"] for s in scores),
        sources=Counter(s["source"] for s in scores),
    )


def collect(jobs, first, identity):
    require(all((OUT / f"worker-{i}.json").exists() for i in range(4)), "Missing worker")
    initial = load_json(step4.INITIAL / "identity.json")
    require(
        initial["policies"] == identity["policies"]
        and pilot_run.object_sha(initial)
        == load_json(step4.DEST / "registration.json")["pilot"]["local_start"],
        "Wrong shared START",
    )
    scores, groups = [], []
    for i, row in enumerate(jobs + first):
        reused = i >= len(jobs)
        root, idx, endpoint = (
            (step4.INITIAL, row["slot"], initial) if reused else (OUT, i, identity)
        )
        batch, rec = pilot_run.trajectory(root, "START", idx, row, endpoint)
        step4.validate_batch(row, batch, identity["policies"]["START"], identity["reference"])
        condition = row.get("condition", "TRAIN_D3")
        draws = [
            dict(dev96.assess(row, r, rec), condition=condition, draw=k)
            for k, r in enumerate(batch)
        ]
        scores.extend(draws)
        groups.append(
            dict(
                condition=condition,
                key=row["key"],
                root_id=row["root_id"],
                reused=reused,
                step=row.get("step"),
                slot=row.get("slot"),
                **summarize(draws),
            )
        )
    dev96.stable(OUT / "draws.jsonl", scores, True)
    dev96.stable(OUT / "groups.jsonl", groups, True)
    summary = {}
    for cond in ("DEV_D2", "DEV_D3", "TRAIN_D3"):
        g = [r for r in groups if r["condition"] == cond]
        summary[cond] = dict(
            n=8 * len(g),
            **{k: sum(s[k] for s in g) for k in ("hits", "J", "mixed", "evidence")},
            positive_groups=sum(s["F"] > 0 for s in g),
            hit_groups=sum(s["hits"] > 0 for s in g),
            hits_histogram={str(k): v for k, v in Counter(s["hits"] for s in g).items()},
            sources=sum((s["sources"] for s in g), Counter()),
        )
    changes = Counter()
    for a, b in zip(groups[:32], groups[32:64], strict=True):
        changes[
            "more" if b["hits"] > a["hits"] else "less" if b["hits"] < a["hits"] else "same"
        ] += 1
    summary["D3_vs_D2_roots"] = changes
    matches = []
    for actual in read_rows(dev96.OUT / "train_audit/groups.jsonl"):
        if actual["variant"] != "D3" or actual["authority"] != "C":
            continue
        (s,) = [x for x in groups if x["key"] == actual["key"]]
        require(
            not s["reused"] or (s["hits"] == actual["hits"] and s["J"] == actual["J_train"]),
            "First G8 changed",
        )
        matches.append(
            dict(
                arm=actual["arm"],
                step=actual["step"],
                slot=actual["slot"],
                frozen=s,
                observed=actual,
            )
        )
    require(len(matches) == 24, "Missing source group")
    dev96.stable(OUT / "matched.jsonl", matches, True)
    dev96.stable(OUT / "summary.json", summary)
    print(summary)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("verify", "generate", "collect"))
    ap.add_argument("--shard", type=int, choices=range(4))
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dev96.validate_deps(False)
    jobs, first = panel(step4.KIT)
    bundle, bindings, states, policies = pilot_run.assets(
        Path("direct").resolve(), Path("model").resolve(), start_only=True
    )
    identity = dict(
        policies=policies,
        reference=bindings["starts"]["b0"]["reference_sha256"],
        protocol="START-G8-DEV64-train9-reuse3",
        schedule=object_sha([jobs, first]),
        recipe=step4.RECIPE,
        code=sha(__file__),
        scorer=sha(dev96.__file__),
        seed=pilot_run.SEED,
    )
    if args.action == "verify":
        dev96.stable(OUT / "identity.json", identity)
        print("Registered", len(jobs), "G8, reusing", len(first))
        return
    require(load_json(OUT / "identity.json") == identity, "Changed START registration")
    if args.action == "collect":
        collect(jobs, first, identity)
        return
    import torch

    i = args.shard
    require(
        i is not None
        and torch.cuda.device_count() == 1
        and torch.cuda.get_device_name() == "NVIDIA A100-SXM4-80GB",
        "Expected single A100",
    )
    with (OUT / f".{i}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        t = time.monotonic()
        engine = Engine(
            bundle, bindings, "b0", OUT / "workers" / str(i), pilot_run.SEED, f"B3-v2/START-{i}"
        )
        state = torch.load(states["START"], map_location="cpu", weights_only=True)
        pilot_run.compare_bits(state["policy"], engine.parameters)
        del state
        engine.runtime.identity.update(experiment_id="B3-v2", arm="START", step=0)
        require(engine.backend.policy_sha256 == policies["START"], "Wrong START")
        for k in range(i, len(jobs), 4):
            row = jobs[k]
            raw, rec = pilot_run.trajectory(OUT, "START", k, row, identity, engine, step4.KIT)
            step4.validate_batch(row, raw, policies["START"], identity["reference"])
            print(k, round(rec["seconds"], 2), flush=True)
        require(
            engine.backend.policy_sha256 == policies["START"]
            and not engine.optimizer.state
            and not engine.step,
            "Unexpected update",
        )
        f = OUT / f"worker-{i}.json"
        if not f.exists():
            write_json(
                f, dict(seconds=time.monotonic() - t, peak_bytes=torch.cuda.max_memory_allocated())
            )


if __name__ == "__main__":
    main()
