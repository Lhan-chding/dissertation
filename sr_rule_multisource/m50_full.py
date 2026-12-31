"""Resume the actual paired fourth-step optimizer states for steps 5 through 24."""

import argparse
import fcntl
import os
import tempfile
import time
from pathlib import Path

from sr_rule_mechanism.runtime.training import (
    Engine,
    load_json,
    object_sha,
    publish,
    require,
    sha,
    verify_files,
    write_json,
    write_rows,
)

from . import (
    dev96,
    step4,
)
from . import (
    m50_fork as fork,
)
from . import (
    m50_panel as panel,
)
from . import (
    m50_repeat as repeats,
)
from . import (
    pilot_run as pilot,
)
from .m50_full_panel import ARMS, FIRST, LAST, OUT, REPS, setup


def parent(rep, arm, plan):
    base = repeats.OUT / f"r{rep}"
    reg = load_json(base / "fork.json")
    require(
        object_sha(reg) == plan["repeats"][str(rep)]["parent"] and reg["repeat"] == rep,
        "Wrong repeat",
    )
    original = base / arm
    old = dict(reg, arm=arm, run_id=f"{reg['run']}/b0/{arm}")
    markers, previous = step4.chain(original, old)
    require(
        len(markers) == 4
        and load_json(original / "RESTORED.json")
        == dict(commit=previous, policy=markers[-1]["policy_sha256"]),
        "Unrestored parent",
    )
    require(
        load_json(original / "genesis.json") == load_json(repeats.BASE / "BI/genesis.json"),
        "Mismatched M50 start",
    )
    ident = dict(
        old,
        code=sha(__file__),
        full_plan=object_sha(plan),
        steps=LAST,
        parent_commit=previous,
        panels=plan["repeats"][str(rep)]["train"],
    )
    return original, markers[-1], ident


def chain(root, ident, marker):
    previous = ident["parent_commit"]
    for i in range(FIRST, LAST + 1):
        path = root / f"step-{i:03d}"
        if not path.exists():
            continue
        current = load_json(path / "COMMIT.json")
        require(
            current["identity"] == ident
            and current["step"] == i == marker["step"] + 1
            and current["previous_commit_sha256"] == previous
            and current["reference_sha256"] == ident["reference"]
            and current["state_sha256"] == sha(path / "state.pt"),
            "Broken continuation",
        )
        verify_files(path, current)
        update = load_json(path / "UPDATE.json")
        require(
            update["policy_before_sha256"] == marker["policy_sha256"]
            and update["policy_after_sha256"] == current["policy_sha256"]
            and update["numerics"]["status"] == "FINITE"
            and update["step"] == i,
            "Update mismatch",
        )
        raw = load_json(path / "raw_index.json")
        require(
            len(raw) == 16 and all(sha(Path(v["file"])) == v["sha256"] for v in raw), "Changed G8"
        )
        marker = current
        previous = sha(path / "COMMIT.json")
    return marker, previous


def train(assets, rows, root, arm, src, prior, ident):
    root.mkdir(exist_ok=True)
    marker, previous = chain(root, ident, prior)
    if (root / "RESTORED.json").exists():
        require(
            marker["step"] == LAST
            and load_json(root / "RESTORED.json")
            == dict(commit=previous, policy=marker["policy_sha256"]),
            "Wrong completion",
        )
        return
    with step4.a100_pair(panel.LEGACY) as devices:
        engine = Engine(assets[0], assets[1], "b0", root / "worker", pilot.SEED, ident["run_id"])
        engine.runtime.identity.update(experiment_id=ident["run"], arm=arm)
        step4.restore(engine, src if marker["step"] == 4 else root, marker)
        print(arm, "restored", engine.step, previous, flush=True)
        for n in range(engine.step + 1, LAST + 1):
            started = time.monotonic()
            engine.backend.storage.gpu_peak_stats(reset=True)
            block = rows[(n - 1) * 16 : n * 16]
            require(len(block) == 16 and all(r["step"] == n for r in block), "Wrong step inputs")
            endpoint = dict(
                ident,
                phase=f"train-{n}",
                previous=previous,
                policies={arm: engine.backend.policy_sha256},
            )
            cache = root / f"rollout-{n:03d}"
            batches = step4.capture(engine, arm, block, cache, endpoint, True)
            for r, (raw, _, _) in zip(block, batches, strict=True):
                panel.validate_raw(r, raw, engine.backend.policy_sha256, ident["reference"])
            sampled = time.monotonic()
            print(arm, n, "update", time.time(), flush=True)
            scores, traces, stats, update = step4.advance(engine, batches, block, arm)
            require(
                engine.step == n and update["policy_before_sha256"] == marker["policy_sha256"],
                "Wrong policy cursor",
            )
            update.update(
                devices=devices,
                peak=engine.backend.storage.gpu_peak_stats(),
                sample_seconds=sampled - started,
                update_seconds=time.monotonic() - sampled,
                reused_m50=False,
            )
            stage = Path(tempfile.mkdtemp(prefix=".commit-", dir=root))
            write_json(
                stage / "raw_index.json",
                [dict(rec, file=str(cache / rec["file"])) for _, _, rec in batches],
            )
            for k, v in (("SCORES", scores), ("TRACES", traces), ("STORAGE", stats)):
                write_rows(stage / (k + ".jsonl"), v)
            write_json(stage / "UPDATE.json", update)
            dest = root / f"step-{n:03d}"
            marker = publish(
                stage, dest, engine, ident, previous, [p.name for p in stage.iterdir()]
            )
            require(marker["policy_sha256"] == update["policy_after_sha256"], "Bad commit")
            previous = sha(dest / "COMMIT.json")
            print(
                arm, n, "committed", round(time.monotonic() - started, 1), time.time(), flush=True
            )
        step4.restore(engine, root, marker)
        require(engine.step == LAST, "Missing final update")
        write_json(
            root / "RESTORED.json", dict(commit=previous, policy=engine.backend.policy_sha256)
        )


def endpoint(root, ident):
    path = root / f"step-{LAST:03d}" / "COMMIT.json"
    rec = load_json(path)
    policy = rec["policy_sha256"]
    previous = sha(path)
    require(
        rec["identity"] == ident
        and rec["step"] == LAST
        and load_json(root / "RESTORED.json") == dict(commit=previous, policy=policy),
        "Endpoint not restored",
    )
    return dict(ident, phase="dev", previous=previous, policies={ident["arm"]: policy})


def evaluate(assets, dev, root, arm, ident, shard):
    import torch

    require(
        torch.cuda.device_count() == 1
        and torch.cuda.get_device_name() == "NVIDIA A100-SXM4-80GB"
        and torch.cuda.mem_get_info()[0] >= 74 * 1024**3,
        "Need idle A100",
    )
    ep = endpoint(root, ident)
    folder = root.parent / "eval"
    tag = f"{arm}-{shard}"
    engine = Engine(
        assets[0],
        assets[1],
        "b0",
        folder / "workers" / tag,
        pilot.SEED,
        f"{ident['run']}/full/dev/{tag}",
    )
    path = root / f"step-{LAST:03d}" / "state.pt"
    require(
        sha(path) == load_json(path.with_name("COMMIT.json"))["state_sha256"], "Wrong eval state"
    )
    state = torch.load(path, map_location="cpu", weights_only=True)
    engine.load_policy(state["policy"], source_step=LAST)
    pilot.compare_bits(state["policy"], engine.parameters)
    del state
    policy = ep["policies"][arm]
    require(engine.backend.policy_sha256 == policy, "Policy drift")
    engine.runtime.identity.update(experiment_id=ident["run"], arm=arm)
    for i in range(shard, len(dev), fork.SHARDS):
        raw, rec = pilot.trajectory(folder, arm, i, dev[i], ep, engine, OUT)
        panel.validate_raw(dev[i], raw, policy, ident["reference"])
        print(tag, i, round(rec["seconds"], 2), flush=True)
    require(
        not engine.step and not engine.optimizer.state and engine.backend.policy_sha256 == policy,
        "Unexpected update",
    )
    dev96.stable(
        folder / f"{tag}.json", dict(run=object_sha(ep), device=os.environ["CUDA_VISIBLE_DEVICES"])
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["train", "eval", "check"])
    ap.add_argument("--rep", required=True, type=int, choices=REPS)
    ap.add_argument("--arm", required=True, choices=ARMS)
    ap.add_argument("--shard", type=int, choices=range(fork.SHARDS))
    a = ap.parse_args()
    require((a.action == "eval") == (a.shard is not None), "Shard required only for eval")
    assets, plan, rows, dev = setup()
    src, marker, ident = parent(a.rep, a.arm, plan)
    root = OUT / f"r{a.rep}" / a.arm
    with (
        repeats.scope(OUT, ident),
        (root.parent / f".{a.action}-{a.arm}-{a.shard}.lock").open("a") as lock,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        step4.KIT = OUT
        if a.action == "train":
            train(assets, rows[a.rep], root, a.arm, src, marker, ident)
        elif a.action == "eval":
            evaluate(assets, dev, root, a.arm, ident, a.shard)
        else:
            print("verified", a.rep, a.arm, marker["step"], object_sha(plan))


if __name__ == "__main__":
    main()
