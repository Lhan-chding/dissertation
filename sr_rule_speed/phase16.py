"""Continue the six selected A_TIES paths from step eight to sixteen."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time

from sr_rule_mechanism.runtime import campaign, queue
from sr_rule_speed import activation, phase8
from sr_rule_speed.phase8_results import ARMS, PARENTS


def phase_entries(plan):
    by_id = {row["id"]: row for row in plan}
    rows = []
    for parent in PARENTS:
        for arm in ARMS:
            cell = f"A_TIES/{parent}/r1/{arm}"
            prior = f"train/{cell}/08"
            for kind, step in [("train", s) for s in (10, 12, 14, 16)] + [("evaluate", 16)]:
                name = f"{kind}/{cell}/{step}"
                row = by_id[name]
                size = 2 if kind == "train" else 1
                if row["deps"] != [prior] or row.get("gpus", 2) != size:
                    raise ValueError(f"Unexpected phase dependency or GPU count for {name}")
                rows.append((row, queue.key(name), {queue.key(prior)}))
                prior = name
    return sorted(rows, key=lambda item: (
        item[0]["id"].startswith("evaluate/"), -int(item[0]["id"].rsplit("/", 1)[1])))


def check_predecessors(run, plan):
    report = json.loads((run / "phase8/COMPLETE.json").read_bytes())
    ids = {row["id"] for row, _, _ in phase8.phase_entries(plan)}
    if report["status"] != "COMPLETE" or set(report["done_ids"]) != ids:
        raise ValueError("Incomplete preceding eight-step stage")
    for parent in PARENTS:
        for arm in ARMS:
            cell = f"A_TIES/{parent}/r1/{arm}"
            task = f"train/{cell}/08"
            path = run / "paths" / cell / "step-008/COMMIT.json"
            done = json.loads((run / "queue/done" / queue.key(task)).read_bytes())
            if (done["id"] != task or Path(done["receipt"]) != path
                    or done["sha256"] != queue.validate_receipt(path)
                    or not path.with_name("state.pt").is_file()):
                raise ValueError(f"Unusable step-eight checkpoint for {task}")


def finish(run, rows):
    from sr_rule_speed.phase16_results import write_report

    with queue.take_lock(run / "phase16/report.lock", blocking=True):
        report = write_report(run)
        queue.write_json(run / "phase16/COMPLETE.json", dict(
            status="COMPLETE", train_segments=24, dev_endpoints=6,
            report=str(report.relative_to(run)), done_ids=sorted(row["id"] for row, _, _ in rows)),
            freeze=True)


def drain(run):
    run = run.resolve()
    plan = json.loads((run / "queue/plan.json").read_bytes())
    check_predecessors(run, plan)
    rows = phase_entries(plan)
    tags = {tag for _, tag, _ in rows}
    q = run / "queue"
    cards = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(cards) != 2 or not all(cards) or len(set(cards)) != 2:
        raise ValueError("Expected exactly two distinct GPUs")
    job = os.environ["SLURM_JOB_ID"]
    active = {}
    stopping = []
    for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda number, frame: stopping.append(number))
    last_publish = float("-inf")

    def heartbeat():
        queue.write_json(q / "workers" / f"{job}.json", dict(
            job=job, host=socket.gethostname(), time=time.time(), phase="A_TIES_r1_step16",
            active=[dict(id=c.row["id"], pid=c.process.pid, gpus=c.cards) for c in active.values()]))

    try:
        while not stopping:
            changed = phase8.collect(q, run, active, job)
            free = [gpu for gpu in cards if all(gpu not in c.cards for c in active.values())]
            if free:
                done = queue.names(q / "done")
                failed = tags & queue.names(q / "failed")
                if tags <= done:
                    finish(run, rows)
                    return 0
                count = len(active)
                phase8.claim(q, rows, done, failed, active, free, job)
                changed |= len(active) != count
                if not active:
                    return int(bool(failed))
            if changed or time.monotonic() - last_publish >= 30:
                heartbeat()
                last_publish = time.monotonic()
            time.sleep(2)
    finally:
        phase8.stop_children(active)
        heartbeat()
    if signal.SIGUSR1 in stopping:
        subprocess.run(["scontrol", "requeue", job], check=True)
        return 0
    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    run = parser.parse_args().run.resolve()
    activation.check_phase8_request(run)
    campaign.check(run)
    raise SystemExit(drain(run))
