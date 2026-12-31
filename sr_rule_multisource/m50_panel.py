"""Pre-register a fresh equal-budget fork from the frozen b0 M50 policy."""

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

from . import dev96, retained, step4
from . import pilot_run as pilot

OUT = Path("m50fork").resolve()
INITIAL = OUT / "shared"
STEPS = 4
DEV = 32
RUN = "B3-M50-retained-v1"
LEGACY = step4.BUNDLE_PATH / "reference/cluster_sources/locked_dependencies/legacy_files"


def plan(s, j):
    """Six roots each update, balanced over the four updates."""
    order = ("RT", "TR")[(j + s // 2) % 2]
    t = j in (0, 2, 5)
    masks = {"R": dict(ONE=1, BI=int(not t)), "T": dict(ONE=0, BI=int(t))}
    if j < 4:
        masks["C"] = dict(ONE=int(j < 3), BI=int(j < 3))
    return (s + j) % 4, order, masks


def material(build, bundle, split, i, stratum, seen):
    root = f"B3M50F1_{split}_{i:03d}"
    k = 2 + stratum % 2
    agg = ("sum", "mean")[stratum // 2]
    case = data.build_b_case(
        bundle,
        dict(
            k=k,
            aggregate=agg,
            world_seed=build.seed(RUN, root),
            planned_conflict=True,
            delta_sign=(-1, 1)[build.seed("direction", root) % 2],
            root_id=root,
        ),
    )
    base = data.materialize(bundle, case, OUT / "rendered")
    image = base["image_sha256"]
    world = object_sha(case["task"]["world"]["series"])
    require(image not in seen and world not in seen, "Repeated chart")
    seen.update((image, world))
    dst = OUT / "data/img" / (image + ".png")
    if not dst.exists():
        shutil.copyfile(base["image_file"], dst)
    base.update(key=root, root_id=root, stratum=f"k{k}_{agg}")
    return base


def make(build, base, split, order, role):
    pair = build.make_row(base, split, "D2", "C" if role == "T" else role, "R")
    triple = build.make_row(base, split, "D3", role, order)
    return retained.extend(pair, triple)


def create(bundle):
    import build

    require(
        Path(build.__file__).resolve() == step4.KIT / "build.py"
        and sha(build.__file__) == retained.BUILD_SHA,
        "Changed build",
    )
    (OUT / "data/img").mkdir(parents=True, exist_ok=True)
    seen = {p.stem for p in (step4.KIT / "data/img").glob("*.png")}
    for f in (
        retained.OUT / "schedule.jsonl",
        step4.KIT / "data/dev.jsonl",
        step4.KIT / "data/train.jsonl",
    ):
        for r in read_rows(f):
            seen.update((r["image_sha256"], object_sha(r["private"]["world"]["series"])))
    train, dev = [], []
    for s in range(STEPS):
        rows = []
        for j in range(6):
            st, order, masks = plan(s, j)
            base = material(build, bundle, "train", 6 * s + j, st, seen)
            for role, mask in masks.items():
                row = make(build, base, "train", order, role)
                rows.append(dict(row, policy_keep=mask, kl_keep=1, step=s + 1))
        rows.sort(key=lambda r: build.seed(RUN, "slot", r["key"]))
        train.extend(dict(r, slot=i) for i, r in enumerate(rows))
    for i in range(DEV):
        base = material(build, bundle, "dev", i, i % 4, seen)
        for order in ("RT", "TR"):
            dev.extend(make(build, base, "dev", order, role) for role in "CRT")
    validate(train, dev)
    dev96.stable(OUT / "train.jsonl", train, True)
    dev96.stable(OUT / "dev.jsonl", dev, True)


def validate(train, dev):
    require(
        len(train) == 64 and len(dev) == 192 and len({x["key"] for x in train + dev}) == 256,
        "Wrong size",
    )
    require(
        len({x["image_sha256"] for x in train + dev}) == 56
        and len({x["root_id"] for x in train + dev}) == 56,
        "Overlap",
    )
    require(len({pilot.seed_for(r) for r in train}) == 64, "Duplicate training RNG")
    for s in range(STEPS):
        rows = train[16 * s : 16 * s + 16]
        require(
            [x["slot"] for x in rows] == list(range(16))
            and all(x["step"] == s + 1 and x["kl_keep"] == 1 for x in rows),
            "Wrong slots",
        )
        for j in range(6):
            _st, order, masks = plan(s, j)
            g = [r for r in rows if r["root_id"] == f"B3M50F1_train_{s * 6 + j:03d}"]
            require(
                len(g) == len(masks)
                and {r["authority"]: r["policy_keep"] for r in g} == masks
                and all(r["order"] == order for r in g),
                "Wrong treatment",
            )
            require(
                len({tuple(r["prompt"].splitlines()[2:]) for r in g}) == 1
                and len({object_sha(r["private"]) for r in g}) == 1,
                "Changed within-root facts",
            )
        for arm in ("ONE", "BI"):
            require(sum(r["policy_keep"][arm] for r in rows) == 9, "Unequal budget")
    for arm, expected in (("ONE", dict(C=6, R=12)), ("BI", dict(C=6, R=6, T=6))):
        for order in ("RT", "TR"):
            require(
                Counter(
                    r["authority"] for r in train if r["order"] == order and r["policy_keep"][arm]
                )
                == expected,
                "Order imbalance",
            )
    for i in range(DEV):
        block = dev[i * 6 : i * 6 + 6]
        require(
            [(x["authority"], x["order"]) for x in block]
            == [(a, o) for o in ("RT", "TR") for a in "CRT"],
            "Missing DEV",
        )
        require(
            len({object_sha(r["private"]) for r in block}) == 1
            and len({r["image_sha256"] for r in block}) == 1,
            "Different world",
        )
        for a, b in zip(block[:3], block[3:], strict=True):
            x, y = a["prompt"].splitlines(), b["prompt"].splitlines()
            require(
                x[:3] + x[3:5][::-1] + x[5:] == y and a["seeds"] == b["seeds"], "Imperfect swap"
            )
    for row in train + dev:
        require(
            row["variant"] == "D3"
            and "REPORT BETA:" in row["prompt"]
            and "Report T BETA:" in row["prompt"],
            "Changed names",
        )
        pilot.public_input(OUT, row)


def setup(verify=False):
    dev96.validate_deps(False)
    assets = pilot.assets(Path("direct").resolve(), Path("model").resolve())
    bundle, bindings, _, policies = assets
    require(
        policies["M50"] == dev96.M50
        and sha(retained.__file__)
        == "24a4ada2ced06f62b54b1e5690d673b6ebcff3f03472d7f8e06dace05ac107c9",
        "Changed basis",
    )
    for file, h in step4.LEGACY.items():
        require(sha(LEGACY / file) == h, "Changed training backend")
    if verify:
        create(bundle)
    train, dev = [read_rows(OUT / f"{k}.jsonl") for k in ("train", "dev")]
    validate(train, dev)
    ident = dict(
        run=RUN,
        policies={"M50": dev96.M50},
        reference=bindings["starts"]["b0"]["reference_sha256"],
        panels=object_sha([train, dev]),
        seed=pilot.SEED,
        recipe=step4.RECIPE,
        code=sha(__file__),
        step4=sha(step4.__file__),
        retained=sha(retained.__file__),
        steps=STEPS,
        primary="BI-ONE both-order Q3 over all 32 fresh roots",
        optimizer="fresh AdamW per arm",
        policy_groups=9,
        kl_groups=16,
        draws_per_group=8,
    )
    if verify:
        dev96.stable(OUT / "registration.json", ident)
    require(load_json(OUT / "registration.json") == ident, "Run mismatch")
    return assets, ident, train, dev


def init(engine, assets):
    import torch

    state = torch.load(assets[2]["M50"], map_location="cpu", weights_only=True)
    engine.load_policy(state["policy"], source_step=0)
    pilot.compare_bits(state["policy"], engine.parameters)
    require(
        engine.backend.policy_sha256 == dev96.M50
        and not engine.optimizer.state
        and engine.step == 0
        and engine.scheduler.last_epoch == 0,
        "Not a fresh M50 fork",
    )


def validate_raw(row, raw, policy, ref):
    # The old validator reads the image relative to the run-specific input directory.
    require(step4.KIT == OUT, "Wrong input root")
    step4.validate_batch(row, raw, policy, ref)
    for r in raw:
        rt = r["input_routing"]
        require(
            r["model_identity"]["dtype"] == "float32"
            and rt["input_tensor_hash"] == r["prompt_tensor_hash"]
            and rt["chat_template_kwargs"] == {"enable_thinking": False}
            and rt["source_image_sha256"] == row["image_sha256"]
            and rt["image_grid_thw"] == [[1, 46, 66]]
            and rt["image_token_count"] == 759
            and rt["input_float_dtype"] == "float32",
            "Routing mismatch",
        )


def shared(assets, ident, train, shard):
    import torch

    require(
        shard in range(4)
        and torch.cuda.device_count() == 1
        and torch.cuda.get_device_name() == "NVIDIA A100-SXM4-80GB"
        and torch.cuda.mem_get_info()[0] >= 74 * 1024**3,
        "Need idle A100",
    )
    INITIAL.mkdir(exist_ok=True)
    with (INITIAL / f".{shard}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.monotonic()
        engine = Engine(
            assets[0],
            assets[1],
            "b0",
            INITIAL / f"worker-{shard}",
            pilot.SEED,
            f"{RUN}/shared-{shard}",
        )
        init(engine, assets)
        engine.runtime.identity.update(experiment_id=RUN, arm="M50")
        step4.KIT = OUT
        for i in range(shard, 16, 4):
            r = train[i]
            raw, rec = pilot.trajectory(INITIAL, "M50", i, r, ident, engine, OUT)
            validate_raw(r, raw, dev96.M50, ident["reference"])
            print(i, round(rec["seconds"], 1))
        require(
            engine.backend.policy_sha256 == dev96.M50 and not engine.optimizer.state,
            "Shared policy changed",
        )
        p = INITIAL / f"shard-{shard}.json"
        if not p.exists():
            write_json(
                p,
                dict(
                    run=object_sha(ident),
                    seconds=time.monotonic() - start,
                    device=os.environ["CUDA_VISIBLE_DEVICES"],
                ),
            )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("verify", "shared"))
    ap.add_argument("--shard", type=int, choices=range(4))
    a = ap.parse_args()
    assets, ident, train, dev = setup(a.action == "verify")
    print("registered", object_sha(ident), len(train), len(dev))
    if a.action == "shared":
        shared(assets, ident, train, a.shard)
