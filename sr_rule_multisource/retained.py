"""Test switching on new B worlds. Keep the two original source names fixed."""

from __future__ import annotations

import argparse
import fcntl
import os
import shutil
import time
from collections import Counter
from pathlib import Path

from sr_rule_mechanism.runtime import data
from sr_rule_mechanism.runtime.training import (
    Engine,
    load_json,
    object_sha,
    read_rows,
    require,
    sha,
    write_json,
)

from . import dev96, step4
from . import pilot_run as pilot

OUT = Path("retained").resolve()
ARMS = ("START", "M50")
BUILD_SHA = "4095971273d3cb5fec50703343ec9634c513284fd7f3e9974c903e45a0d72c62"


def extend(pair, triple):
    """One fixed extension. The only variable line across authorities is the directive."""
    auth = triple["authority"]
    order = triple["order"]
    require(
        order in ("RT", "TR")
        and auth in ("C", "R", "T")
        and pair["authority"] == ("C" if auth == "T" else auth)
        and all(pair[k] == triple[k] for k in ("root_id", "image_sha256", "assistant_prefill"))
        and pair["private"]["query"] == triple["private"]["query"]
        and all(pair["private"]["values"][a] == triple["private"]["values"][a] for a in "CR"),
        "Mismatched tasks",
    )
    a = pair["prompt"].splitlines()
    b = triple["prompt"].splitlines()
    require(
        len(a) == 11
        and len(b) == 12
        and a[0] == b[0]
        and a[3].startswith("REPORT BETA: ")
        and "The separate report contains ReportBeta" in a[2]
        and a[2].count("Both are") == 1
        and b[3 + order.index("R")].replace("Report R BETA:", "REPORT BETA:") == a[3]
        and b[3 + order.index("T")].startswith("Report T BETA: "),
        "Template drift",
    )
    blocks = {"R": a[3], "T": b[3 + order.index("T")]}
    directive = b[1] if auth == "T" else a[1]
    desc = a[2].replace(
        "Both are",
        'Here, "the report" means REPORT BETA. Report T is an additional source '
        "of ReportBeta values. All three are",
    )
    a[6] = a[6].replace("Either source", "Any source") + " Use cells from at most one report."
    prompt = "\n".join([a[0], directive, desc, *(blocks[k] for k in order), *a[4:]])
    return dict(triple, prompt=prompt, condition=order, key=triple["key"] + "." + order)


def build_panel(bundle):
    import build

    require(
        Path(build.__file__).resolve() == step4.KIT / "build.py"
        and sha(build.__file__) == BUILD_SHA,
        "Wrong generator",
    )
    image_dir = OUT / "data/img"
    image_dir.mkdir(parents=True, exist_ok=True)
    seen = {p.stem for p in (step4.KIT / "data/img").glob("*.png")}
    schedule = []
    worlds = set()
    for i in range(32):
        k = 2 + (i // 8) % 2
        agg = "mean" if i >= 16 else "sum"
        root = f"B3_RETAIN_20261231_{i:03d}"
        slot = dict(
            k=k,
            aggregate=agg,
            world_seed=build.seed("retain-world", root),
            planned_conflict=True,
            delta_sign=1 if i % 2 else -1,
            root_id=root,
        )
        case = data.build_b_case(bundle, slot)
        base = data.materialize(bundle, case, OUT / "rendered")
        image = base["image_sha256"]
        world = object_sha(case["task"]["world"]["series"])
        require(image not in seen and world not in worlds, "Reused chart")
        seen.add(image)
        worlds.add(world)
        target = image_dir / (image + ".png")
        if not target.exists():
            shutil.copyfile(base["image_file"], target)
        base.update(key=root, root_id=root, stratum=f"k{k}_{agg}")
        pair = {a: dict(build.make_row(base, "retain", "D2", a, "R"), condition="D2") for a in "CR"}
        schedule.extend(pair.values())
        for order in ("RT", "TR"):
            for a in "CRT":
                triple = build.make_row(base, "retain", "D3", a, order)
                schedule.append(extend(pair.get(a, pair["C"]), triple))
    validate(schedule)
    return schedule


def validate(rows):
    require(
        len(rows) == len({x["key"] for x in rows}) == 256
        and len({x["image_sha256"] for x in rows}) == 32,
        "Incomplete schedule",
    )
    require(
        Counter(r["stratum"] for r in rows)
        == {f"k{k}_{a}": 64 for k in (2, 3) for a in ("sum", "mean")},
        "Unbalanced",
    )
    for i in range(0, 256, 8):
        group = rows[i : i + 8]
        require(
            [(r["condition"], r["authority"]) for r in group]
            == [(c, a) for c in ("D2", "RT", "TR") for a in ("CR" if c == "D2" else "CRT")],
            "Bad panel",
        )
        require(
            all(len({r[k] for r in group}) == 1 for k in ("root_id", "image_sha256")),
            "Unmatched roots",
        )
        for a in "CRT":
            require(
                len({pilot.seed_for(r) for r in group if r["authority"] == a}) == 1, "Wrong seed"
            )
        for u, v in zip(group[2:5], group[5:], strict=True):
            x, y = u["prompt"].splitlines(), v["prompt"].splitlines()
            require(
                x[:3] + x[3:5][::-1] + x[5:] == y and u["private"] == v["private"],
                "Not a pure order swap",
            )
        for part in (group[:2], group[2:5], group[5:]):
            lines = [r["prompt"].splitlines() for r in part]
            require(
                len({tuple(x[:1] + x[2:]) for x in lines}) == 1
                and len({x[1] for x in lines}) == len(part),
                "Authority leak",
            )


def generate(arm, shard, jobs, identity, assets):
    import torch

    bundle, bindings, states, policies = assets
    require(
        shard in (0, 1)
        and arm in ARMS
        and torch.cuda.device_count() == 1
        and torch.cuda.get_device_name() == "NVIDIA A100-SXM4-80GB"
        and torch.cuda.mem_get_info()[0] >= 74 * 1024**3,
        "Need idle A100",
    )
    tag = f"{arm}-{shard}"
    with (OUT / f".{tag}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        t = time.monotonic()
        engine = Engine(
            bundle, bindings, "b0", OUT / "workers" / tag, pilot.SEED, "B3-retained/" + tag
        )
        state = torch.load(states[arm], map_location="cpu", weights_only=True)
        if arm == "M50":
            engine.load_policy(state["policy"], source_step=24)
        pilot.compare_bits(state["policy"], engine.parameters)
        del state
        engine.runtime.identity.update(experiment_id="B3-retained", arm=arm, step=pilot.STEPS[arm])
        require(engine.backend.policy_sha256 == policies[arm], "Wrong policy")
        print("loaded", tag)
        for i, row in enumerate(jobs):
            if (i // 8) % 2 != shard:
                continue
            batch, rec = pilot.trajectory(OUT, arm, i, row, identity, engine, OUT)
            dev96.check_raw(row, batch[0], policies[arm], identity["reference"], OUT)
            print(i, round(rec["seconds"], 2))
        require(
            not engine.step
            and not engine.optimizer.state
            and engine.backend.policy_sha256 == policies[arm],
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


def collect(jobs, identity):
    from .retained_report import summarize

    scores = []
    pixels = {}
    inputs = {}
    for arm in ARMS:
        for shard in range(2):
            require(
                load_json(OUT / f"{arm}-{shard}.json")["run"] == object_sha(identity),
                "Incomplete shard",
            )
        for i, row in enumerate(jobs):
            (raw,), rec = pilot.trajectory(OUT, arm, i, row, identity)
            image = dev96.check_raw(row, raw, identity["policies"][arm], identity["reference"], OUT)
            require(
                pixels.setdefault(row["root_id"], image) == image
                and inputs.setdefault(i, raw["prompt_tensor_hash"]) == raw["prompt_tensor_hash"],
                "Changed tensors",
            )
            s = dev96.assess(row, raw, rec)
            scores.append(dict(s, arm=arm, stratum=row["stratum"], full_text=raw["full_text"]))
    dev96.stable(OUT / "scores.jsonl", scores, True)
    report = summarize(scores)
    dev96.stable(OUT / "summary.json", report)
    print(report["counts"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("verify", "generate", "collect"))
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--shard", type=int, choices=(0, 1))
    args = ap.parse_args()
    dev96.validate_deps(False)
    assets = pilot.assets(Path("direct").resolve(), Path("model").resolve())
    bundle, bindings, _, policies = assets
    require(
        policies["M50"] == dev96.M50
        and policies["START"] == load_json(dev96.OUT / "start/identity.json")["policies"]["START"],
        "Wrong policies",
    )
    path = OUT / "schedule.jsonl"
    if args.action == "verify":
        dev96.stable(path, build_panel(bundle), True)
    jobs = read_rows(path)
    validate(jobs)
    for row in jobs:
        pilot.public_input(OUT, row)
    identity = dict(
        protocol="B3-retained-32-v1",
        policies=policies,
        reference=bindings["starts"]["b0"]["reference_sha256"],
        schedule=sha(path),
        recipe=step4.RECIPE,
        code=sha(__file__),
        generator=BUILD_SHA,
        scorer=sha(dev96.__file__),
        seed=pilot.SEED,
    )
    if args.action == "verify":
        dev96.stable(OUT / "identity.json", identity)
        print("Registered", len(jobs), "per arm")
        return
    require(identity == load_json(OUT / "identity.json"), "Changed retained registration")
    if args.action == "generate":
        generate(args.arm, args.shard, jobs, identity, assets)
    else:
        collect(jobs, identity)


if __name__ == "__main__":
    main()
