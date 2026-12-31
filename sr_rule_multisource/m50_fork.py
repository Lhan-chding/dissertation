"""Fresh paired updates at M50, retaining native step commits and the b0 KL anchor."""

from __future__ import annotations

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
    read_rows,
    require,
    sha,
    write_json,
    write_rows,
)

from . import dev96, m50_report, step4
from . import m50_panel as panel
from . import pilot_run as pilot

OUT = panel.OUT
SHARDS = 4


def shared(ident, rows, arm):
    batches = []
    for i in range(4):
        require(
            load_json(panel.INITIAL / f"shard-{i}.json")["run"] == object_sha(ident),
            "Wrong shared batch",
        )
    for row in rows[:16]:
        raw, rec = pilot.trajectory(panel.INITIAL, "M50", row["slot"], row, ident)
        panel.validate_raw(row, raw, dev96.M50, ident["reference"])
        scores = step4.score_batch(row, raw, arm, rec, sha(__file__))
        batches.append((raw, scores, rec))
    return batches


def registration(ident, rows, seal):
    samples = {a: shared(ident, rows, a) for a in step4.ARMS}
    left, right = samples.values()
    for (_, x, r), (_, y, t) in zip(left, right, strict=True):
        require(
            r == t
            and all(
                all(
                    a[k] == b[k]
                    for k in ("full_text", "J_train", "target", "prompt_tensor_hash", "adv_raw")
                )
                for a, b in zip(x, y, strict=True)
            ),
            "Different shared samples",
        )
    # step4.chain uses START to refer to the new optimizer's step-zero policy.
    reg = dict(
        ident,
        policies={"START": dev96.M50, "M50": dev96.M50},
        shared=object_sha([v[2] for v in left]),
        trainer=sha(__file__),
        report=sha(m50_report.__file__),
    )
    f = OUT / "fork.json"
    if seal:
        dev96.stable(f, reg)
    require(reg == load_json(f), "Different training identity")
    return reg, samples


def branch(reg, arm):
    return dict(reg, arm=arm, run_id=f"{panel.RUN}/b0/{arm}")


def train(assets, reg, rows, arm, first):
    root = OUT / arm
    root.mkdir(exist_ok=True)
    ident = branch(reg, arm)
    markers, previous = step4.chain(root, ident)
    if (root / "RESTORED.json").exists():
        require(
            len(markers) == 4 and load_json(root / "RESTORED.json")["commit"] == previous,
            "Invalid completed branch",
        )
        return
    with step4.a100_pair(panel.LEGACY) as devices:
        engine = Engine(assets[0], assets[1], "b0", root / "worker", pilot.SEED, ident["run_id"])
        panel.init(engine, assets)
        engine.runtime.identity.update(experiment_id=panel.RUN, arm=arm)
        genesis = engine.snapshot()
        require(
            genesis["reference_sha256"] == reg["reference"]
            and genesis["policy_sha256"] == dev96.M50,
            "Wrong fork",
        )
        init = {
            k: genesis[k]
            for k in (
                "policy_sha256",
                "reference_sha256",
                "optimizer_sha256",
                "scheduler_sha256",
                "step",
                "train_seed",
            )
        }
        dev96.stable(root / "genesis.json", init)
        del genesis
        if markers:
            step4.restore(engine, root, markers[-1])
        for step in range(len(markers) + 1, 5):
            started = time.monotonic()
            engine.backend.storage.gpu_peak_stats(reset=True)
            groups = rows[16 * (step - 1) : 16 * step]
            endpoint = dict(
                ident,
                phase=f"train-{step}",
                previous=previous,
                policies={arm: engine.backend.policy_sha256},
            )
            cache = root / f"rollout-{step:03d}"
            print(arm, step, "shared replay" if step == 1 else "sampling", time.time())
            batches = (
                first if step == 1 else step4.capture(engine, arm, groups, cache, endpoint, True)
            )
            for r, (raw, _, _) in zip(groups, batches, strict=True):
                panel.validate_raw(r, raw, engine.backend.policy_sha256, reg["reference"])
            sampled = time.monotonic()
            print(arm, step, "update", time.time())
            scores, traces, stats, update = step4.advance(engine, batches, groups, arm)
            require(engine.step == step, "Wrong update")
            update.update(
                devices=devices,
                peak=engine.backend.storage.gpu_peak_stats(),
                sample_seconds=sampled - started,
                update_seconds=time.monotonic() - sampled,
                reused_m50=step == 1,
            )
            stage = Path(tempfile.mkdtemp(prefix=".commit-", dir=root))
            source = panel.INITIAL if step == 1 else cache
            write_json(
                stage / "raw_index.json",
                [dict(r, file=str(source / r["file"])) for _, _, r in batches],
            )
            for k, v in (("SCORES", scores), ("TRACES", traces), ("STORAGE", stats)):
                write_rows(stage / (k + ".jsonl"), v)
            write_json(stage / "UPDATE.json", update)
            dest = root / f"step-{step:03d}"
            marker = publish(
                stage, dest, engine, ident, previous, [p.name for p in stage.iterdir()]
            )
            require(marker["policy_sha256"] == update["policy_after_sha256"], "Checkpoint drift")
            previous = sha(dest / "COMMIT.json")
            markers.append(marker)
            print(arm, step, "committed", round(time.monotonic() - started, 1), time.time())
        step4.restore(engine, root, markers[-1])
        write_json(
            root / "RESTORED.json", dict(commit=previous, policy=engine.backend.policy_sha256)
        )


def endpoint(reg, arm):
    if arm == "M50":
        return dict(reg, phase="dev", arm=arm, policies={arm: dev96.M50})
    root = OUT / arm
    marker = load_json(root / "step-004/COMMIT.json")
    previous = sha(root / "step-004/COMMIT.json")
    require(
        marker["identity"] == branch(reg, arm)
        and marker["step"] == 4
        and load_json(root / "RESTORED.json")
        == dict(commit=previous, policy=marker["policy_sha256"]),
        "Endpoint not restored",
    )
    return dict(
        reg, phase="dev", arm=arm, policies={arm: marker["policy_sha256"]}, previous=previous
    )


def evaluate(assets, reg, dev, arm, shard):
    import torch

    require(
        shard in range(SHARDS)
        and torch.cuda.device_count() == 1
        and torch.cuda.get_device_name() == "NVIDIA A100-SXM4-80GB"
        and torch.cuda.mem_get_info()[0] >= 74 * 1024**3,
        "Expected idle A100",
    )
    identity = endpoint(reg, arm)
    policy = identity["policies"][arm]
    tag = f"{arm}-{shard}"
    t = time.monotonic()
    folder = OUT / "eval"
    engine = Engine(
        assets[0], assets[1], "b0", folder / "workers" / tag, pilot.SEED, f"{panel.RUN}/dev/{tag}"
    )
    if arm == "M50":
        panel.init(engine, assets)
    else:
        path = OUT / arm / "step-004/state.pt"
        require(
            sha(path) == load_json(path.with_name("COMMIT.json"))["state_sha256"],
            "Wrong checkpoint",
        )
        state = torch.load(path, map_location="cpu", weights_only=True)
        engine.load_policy(state["policy"], source_step=4)
        pilot.compare_bits(state["policy"], engine.parameters)
        del state
    require(engine.backend.policy_sha256 == policy, "Wrong policy")
    engine.runtime.identity.update(experiment_id=panel.RUN, arm=arm)
    for i in range(shard, len(dev), SHARDS):
        row = dev[i]
        raw, rec = pilot.trajectory(folder, arm, i, row, identity, engine, OUT)
        panel.validate_raw(row, raw, policy, reg["reference"])
        print(tag, i, round(rec["seconds"], 2))
    require(
        not engine.step and not engine.optimizer.state and engine.backend.policy_sha256 == policy,
        "Unexpected update",
    )
    f = folder / (tag + ".json")
    if not f.exists():
        write_json(
            f,
            dict(
                run=object_sha(identity),
                seconds=time.monotonic() - t,
                peak=torch.cuda.max_memory_allocated(),
                device=os.environ["CUDA_VISIBLE_DEVICES"],
            ),
        )


def collect(reg, train_rows, dev):
    scores, training = [], []
    pixels = {}
    folder = OUT / "eval"
    require(
        load_json(OUT / "ONE/genesis.json") == load_json(OUT / "BI/genesis.json"), "Mismatched fork"
    )
    for arm in m50_report.ARMS:
        identity = endpoint(reg, arm)
        if arm != "M50":
            root = OUT / arm
            markers, commit = step4.chain(root, branch(reg, arm))
            require(
                len(markers) == 4 and commit == identity["previous"], "Missing committed update"
            )
            for n in range(1, 5):
                path = root / f"step-{n:03d}"
                vals = read_rows(path / "SCORES.jsonl")
                traces = read_rows(path / "TRACES.jsonl")
                require(len(vals) == len(traces) == 128, "Missing trace")
                for s, t in zip(vals, traces, strict=True):
                    row = train_rows[(n - 1) * 16 + s["slot"]]
                    require(
                        s["request_id"] == t["row_id"]
                        and s["adv_used"] == t["advantage"]
                        and s["policy_keep"] == row["policy_keep"][arm]
                        and s["key"] == row["key"],
                        "Incorrect training trace",
                    )
                training.extend(vals)
        for shard in range(SHARDS):
            require(
                load_json(folder / f"{arm}-{shard}.json")["run"] == object_sha(identity),
                "Missing DEV worker",
            )
        for i, row in enumerate(dev):
            raw, rec = pilot.trajectory(folder, arm, i, row, identity)
            panel.validate_raw(row, raw, identity["policies"][arm], reg["reference"])
            img = raw[0]["input_routing"]["processed_pixel_sha256"]
            require(pixels.setdefault(row["root_id"], img) == img, "Different pixels")
            scores.extend(step4.score_batch(row, raw, arm, rec, sha(__file__)))
    metrics = m50_report.summarize(scores)
    dev96.stable(OUT / "scores.jsonl", scores, True)
    dev96.stable(OUT / "training.json", m50_report.train_summary(training))
    dev96.stable(OUT / "results.json", metrics)
    print(metrics["primary"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("seal", "train", "eval", "collect"))
    ap.add_argument("--arm", choices=m50_report.ARMS)
    ap.add_argument("--shard", type=int, choices=range(SHARDS))
    a = ap.parse_args()
    assets, ident, rows, dev = panel.setup()
    step4.KIT = OUT
    reg, samples = registration(ident, rows, a.action == "seal")
    print(a.action, object_sha(reg), time.time())
    with (OUT / f".{a.action}-{a.arm}-{a.shard}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.action == "train":
            require(a.arm in step4.ARMS and a.shard is None, "Specify training branch")
            train(assets, reg, rows, a.arm, samples[a.arm])
        if a.action == "eval":
            require(a.arm in m50_report.ARMS and a.shard is not None, "Specify DEV shard")
            evaluate(assets, reg, dev, a.arm, a.shard)
        if a.action == "collect":
            collect(reg, rows, dev)


if __name__ == "__main__":
    main()
