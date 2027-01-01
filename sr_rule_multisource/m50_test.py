"""Local, inference-only replication on the sealed 256-root multisource panel."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from sr_rule_mechanism.runtime.training import (
    Engine,
    load_json,
    object_sha,
    read_rows,
    require,
    sha,
    write_json,
    write_rows,
)

from . import (
    dev96,
    m50_observe,
    m50_repeat_report,
    m50_test_qa,
    m50_test_report,
    scoring,
    step4,
)
from . import (
    m50_full as full,
)
from . import (
    m50_panel as panel,
)
from . import (
    m50_queue as queue,
)
from . import (
    m50_repeat as repeat,
)
from . import (
    m50_test_panel as inputs,
)
from . import (
    pilot_run as pilot,
)

OUT = inputs.OUT
STATE = OUT / "queue"
LABELS = ("M50", *(f"r{i}-{a}" for i in full.REPS for a in full.ARMS))
SHARDS = 5
SIZE = 256 * 6
MODULE = "sr_rule_multisource.m50_test"
BUSY = 75


def files():
    mods = (
        inputs,
        m50_test_qa,
        m50_test_report,
        pilot,
        step4,
        scoring,
        queue,
        full,
        panel,
        repeat,
        m50_observe,
        m50_repeat_report,
        dev96,
    )
    return {MODULE: sha(__file__), **{m.__name__: sha(m.__file__) for m in mods}}


def seal():
    require(not (STATE / "supervisor.json").exists(), "Already started")
    _, plan, rows = inputs.setup()
    require(len(rows) == SIZE and all("group_seed" not in r for r in rows), "Expected single draws")
    qa = m50_test_qa.audit(rows, OUT)
    record = dict(
        plan=object_sha(plan),
        rows=object_sha(rows),
        qa=qa,
        code=files(),
        labels=list(LABELS),
        shards=SHARDS,
        total=SIZE * len(LABELS),
        recipe=step4.RECIPE,
    )
    dev96.stable(OUT / "SEALED.json", record)
    print("SEALED", object_sha(record), len(rows), qa)


def sealed():
    rec = load_json(OUT / "SEALED.json")
    rows, plan = read_rows(OUT / "test.jsonl"), load_json(OUT / "plan.json")
    require(
        rec["code"] == files()
        and rec["rows"] == object_sha(rows)
        and rec["plan"] == object_sha(plan)
        and rec["recipe"] == step4.RECIPE
        and step4.RECIPE["temperature"] == 1.0
        and len(rows) == SIZE,
        "Changed sealed panel or code",
    )
    return object_sha(rec), plan, rows


def parent_done(base):
    q = base / "queue"
    require(not (q / "FAILED.json").exists(), "Training queue failed")
    if not (q / "COMPLETE.json").exists():
        return False
    complete = load_json(q / "COMPLETE.json")
    jobs = list(queue.jobs(True))
    plan = load_json(q / "plan.json")
    require(
        complete["jobs"] == len(jobs) == 34
        and plan["max_gpu"] == 5
        and plan["jobs"] == json.loads(json.dumps([vars(j) for j in jobs])),
        "Wrong training queue",
    )
    for j in jobs:
        ok = load_json(q / (j.name + ".ok.json"))
        require(
            ok["rc"] == 0
            and ok["outputs"] == list(j.outputs)
            and all((base / p).is_file() for p in j.outputs),
            f"Invalid predecessor {j.name}",
        )
    results = {i: load_json(base / f"r{i}/results.json") for i in full.REPS}
    expected = m50_repeat_report.summary(results)
    expected["step4_deltas_pp"] = [results[i]["step4"]["delta_pp"] for i in full.REPS]
    require(
        complete["result"] == load_json(base / "summary.json") == expected,
        "Training summary mismatch",
    )
    return True


def model(label, plan):
    if label == "M50":
        return dict(arm=label, policy=dev96.M50, state=pilot.POLICY_FILES[label])
    rep, arm = label.split("-")
    root = full.OUT / rep / arm
    _, _, ident = full.parent(int(rep[1:]), arm, plan)
    ep = full.endpoint(root, ident)
    marker = load_json(root / "step-024/COMMIT.json")
    require(
        marker["reference_sha256"] == plan["reference"]
        and marker["state_sha256"] == sha(root / "step-024/state.pt"),
        "Wrong final state",
    )
    return dict(
        arm=arm, policy=ep["policies"][arm], commit=ep["previous"], state=marker["state_sha256"]
    )


def gate(digest, plan):
    require(parent_done(full.OUT), "Incomplete predecessor")
    original = load_json(full.OUT / "plan.json")
    require(
        plan["full_plan"] == object_sha(original)
        and original["last"] == 24
        and plan["reference"] == original["reference"],
        "Wrong parent run",
    )
    return dict(
        seal=digest,
        parent=sha(full.OUT / "queue/COMPLETE.json"),
        dev={str(i): sha(full.OUT / f"r{i}/results.json") for i in full.REPS},
        models={label: model(label, original) for label in LABELS},
    )


def identity(label, gate_record, plan):
    spec = gate_record["models"][label]
    return dict(
        run=plan["run"],
        phase="test256",
        model=label,
        gate=object_sha(gate_record),
        arm=spec["arm"],
        reference=plan["reference"],
        policies={spec["arm"]: spec["policy"]},
    )


def indices(shard):
    return range(shard, SIZE, SHARDS)


def tag(label, shard):
    return f"{label}-{shard}"


def receipt(label, shard, ep):
    return dict(run=object_sha(ep), model=label, shard=shard, draws=len(indices(shard)))


def worker(label, shard, expected):
    import torch

    digest, plan, rows = sealed()
    g = load_json(STATE / "READY.json")
    require(
        object_sha(g) == expected
        and g["seal"] == digest
        and sha(full.OUT / "queue/COMPLETE.json") == g["parent"],
        "Worker not authorized",
    )
    spec = g["models"][label]
    arm = spec["arm"]
    ep = identity(label, g, plan)
    folder = OUT / "eval" / label
    name = tag(label, shard)
    assets = pilot.assets(Path("direct").resolve(), Path("model").resolve())
    require(
        torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA A100-SXM4-80GB",
        "Wrong GPU",
    )
    if torch.cuda.mem_get_info()[0] < 74 * 1024**3:
        return BUSY
    with (STATE / f".{name}.lock").open("a") as lock, repeat.scope(OUT, plan):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        step4.KIT = OUT
        engine = Engine(
            assets[0],
            assets[1],
            "b0",
            folder / "workers" / name,
            pilot.SEED,
            f"{plan['run']}/{name}",
        )
        if label == "M50":
            panel.init(engine, assets)
        else:
            path = full.OUT / label.split("-")[0] / arm / "step-024/state.pt"
            require(sha(path) == spec["state"], "Changed evaluation checkpoint")
            state = torch.load(path, map_location="cpu", weights_only=True)
            engine.load_policy(state["policy"], source_step=24)
            pilot.compare_bits(state["policy"], engine.parameters)
            del state
        require(engine.backend.policy_sha256 == spec["policy"], "Wrong loaded policy")
        engine.runtime.identity.update(experiment_id=plan["run"], arm=arm)
        for i in indices(shard):
            require(
                not (folder / "raw" / arm / f"{i:03d}").exists(), "Attempted draw already exists"
            )
            raw, rec = pilot.trajectory(folder, arm, i, rows[i], ep, engine, OUT)
            panel.validate_raw(rows[i], raw, spec["policy"], ep["reference"])
            print(name, i, round(rec["seconds"], 2), flush=True)
        require(
            not engine.step
            and not engine.optimizer.state
            and engine.backend.policy_sha256 == spec["policy"],
            "Unexpected policy update",
        )
        write_json(STATE / (name + ".ok.json"), receipt(label, shard, ep))
    return 0


def collect(g):
    digest, plan, rows = sealed()
    require(g == gate(digest, plan), "Parent changed during test")
    scores = {}
    pixels = {}
    with repeat.scope(OUT, plan):
        step4.KIT = OUT
        for label in LABELS:
            ep = identity(label, g, plan)
            arm = ep["arm"]
            folder = OUT / "eval" / label
            for shard in range(SHARDS):
                require(
                    load_json(STATE / (tag(label, shard) + ".ok.json"))
                    == receipt(label, shard, ep),
                    "Missing shard",
                )
            draws = []
            for i, row in enumerate(rows):
                raw, rec = pilot.trajectory(folder, arm, i, row, ep)
                panel.validate_raw(row, raw, ep["policies"][arm], plan["reference"])
                pixel = raw[0]["input_routing"]["processed_pixel_sha256"]
                require(pixels.setdefault(row["root_id"], pixel) == pixel, "Mismatched pixels")
                (s,) = step4.score_batch(row, raw, arm, rec, sha(__file__))
                draws.append(m50_observe.observation(s))
            scores[label] = draws
            write_rows(folder / "scores.jsonl", draws)
    require(len(set(pixels.values())) == 256, "Repeated processed chart")
    dev = {str(i): load_json(full.OUT / f"r{i}/results.json") for i in full.REPS}
    results = m50_test_report.summarize(scores, rows, dev)
    report = OUT / "SUMMARY_zh.md"
    with report.open("x") as f:
        f.write(m50_test_report.render(results))
    write_json(OUT / "results.json", results)
    write_json(
        STATE / "COMPLETE.json",
        dict(
            time=queue.stamp(),
            gate=object_sha(g),
            models=len(scores),
            draws=sum(map(len, scores.values())),
            results=sha(OUT / "results.json"),
            report=sha(report),
        ),
    )


def heartbeat(phase, **extra):
    tmp = STATE / ".status.tmp"
    tmp.write_text(
        json.dumps(dict(pid=os.getpid(), time=queue.stamp(), phase=phase, **extra)) + "\n"
    )
    tmp.replace(STATE / "status.json")


def run_shards(g, plan):
    pending = [(label, i) for label in LABELS for i in range(SHARDS)]
    running = {}
    done = 0
    previous = set()
    attempts = 0
    errors = 0
    while pending or running:
        for job, (proc, card) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del running[job]
            label, i = job
            name = tag(*job)
            path = STATE / (name + ".ok.json")
            directory = OUT / "eval" / label
            if rc == BUSY and not path.exists() and not (directory / "workers" / name).exists():
                raw = directory / "raw" / g["models"][label]["arm"]
                require(not any((raw / f"{k:03d}").exists() for k in indices(i)), "Previous draw")
                previous.clear()
                pending.insert(0, job)
                print(queue.stamp(), "GPU busy before loading", name, card)
                continue
            require(
                rc == 0 and load_json(path) == receipt(label, i, identity(label, g, plan)),
                f"Failed shard {name} rc={rc}",
            )
            done += 1
            print(queue.stamp(), "verified", name)
        reserved = {card for _, card in running.values()}
        if pending and len(reserved) < queue.MAX_GPU:
            try:
                available = queue.idle(reserved)
                errors = 0
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                available = []
                errors += 1
                print(queue.stamp(), "holding GPU admission", error)
                if errors >= 60:
                    raise
            ready = [c for c in available if c in previous]
            previous = set(available)
            for card in ready:
                if not pending or len(running) >= queue.MAX_GPU:
                    break
                job = pending.pop(0)
                name = tag(*job)
                attempts += 1
                cmd = [
                    sys.executable,
                    "-P",
                    "-B",
                    "-u",
                    "-m",
                    MODULE,
                    "worker",
                    job[0],
                    str(job[1]),
                    object_sha(g),
                ]
                with (STATE / f"{attempts:04d}-{name}.log").open("xb") as log:
                    p = subprocess.Popen(
                        cmd,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        env=dict(os.environ, CUDA_VISIBLE_DEVICES=card),
                    )
                running[job] = (p, card)
                previous.discard(card)
                print(queue.stamp(), "start", name, card, p.pid)
        heartbeat(
            "evaluating",
            done=done,
            pending=len(pending),
            running={tag(*j): dict(pid=p.pid, card=c) for j, (p, c) in running.items()},
        )
        if pending or running:
            time.sleep(10)
    require(done == SHARDS * len(LABELS), "Incomplete evaluation")


def supervise():
    STATE.mkdir(exist_ok=True)
    with (STATE / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_json(
            STATE / "supervisor.json", dict(pid=os.getpid(), sid=os.getsid(0), time=queue.stamp())
        )
        try:
            digest, plan, _ = sealed()
            parent = full.OUT / "queue"
            while not parent_done(full.OUT):
                status = load_json(parent / "status.json")
                require(
                    Path("/proc", str(status["pid"])).exists()
                    or (parent / "COMPLETE.json").exists(),
                    "Training supervisor stopped",
                )
                heartbeat(
                    "waiting_for_full24",
                    seal=digest,
                    parent=status["pid"],
                    done=len(status["done"]),
                    running=list(status["running"]),
                )
                time.sleep(30)
            heartbeat("checking_endpoints")
            require(sealed()[0] == digest, "Seal changed while waiting")
            g = gate(digest, plan)
            write_json(STATE / "READY.json", g)
            run_shards(g, plan)
            heartbeat("scoring")
            collect(g)
            heartbeat("complete")
        except BaseException:
            write_json(
                STATE / "FAILED.json", dict(time=queue.stamp(), error=traceback.format_exc())
            )
            heartbeat("failed")
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("seal")
    commands.add_parser("supervise")
    p = commands.add_parser("worker")
    p.add_argument("label", choices=LABELS)
    p.add_argument("shard", choices=range(SHARDS), type=int)
    p.add_argument("gate_sha")
    args = parser.parse_args()
    if args.action == "seal":
        seal()
    elif args.action == "supervise":
        supervise()
    else:
        raise SystemExit(worker(args.label, args.shard, args.gate_sha))
