"""Run the six final training endpoints and their frozen AUTH_MAIN questions."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from sr_rule_mechanism.runtime import campaign, queue
from sr_rule_speed import activation, phase8, phase16
from sr_rule_speed.phase8_results import ARMS, PARENTS


def phase_entries(run, plan):
    by_id = {row["id"]: row for row in plan}
    training, main = [], []
    for parent in PARENTS:
        for arm in ARMS:
            cell = f"A_TIES/{parent}/r1/{arm}"
            prior = f"train/{cell}/16"
            for step in (18, 20, 22, 24):
                task = f"train/{cell}/{step}"
                row = by_id[task]
                if row["deps"] != [prior] or row.get("gpus", 2) != 2:
                    raise ValueError(f"Invalid frozen training segment {task}")
                training.append((row, queue.key(task), {queue.key(prior)}))
                prior = task
            # Shard receipts live outside the full multi-panel endpoint.
            for shard in range(8):
                task = f"main24/{cell}/{shard:02d}"
                receipt = run / "phase24/main" / cell / f"shard-{shard:02d}/RECEIPT.json"
                row = dict(id=task, deps=[prior], gpus=1, receipt=str(receipt), argv=[
                    sys.executable, "-m", "sr_rule_speed.phase24_eval", "--run", str(run),
                    "--parent", parent, "--arm", arm, "--shard", str(shard)])
                main.append((row, queue.key(task), {queue.key(prior)}))
    training.sort(key=lambda item: -int(item[0]["id"].rsplit("/", 1)[1]))
    # Work across endpoints at each shard index to balance generation length.
    main.sort(key=lambda item: int(item[0]["id"].rsplit("/", 1)[1]))
    return training + main


def check_predecessors(run, plan):
    receipt = json.loads((run / "phase16/COMPLETE.json").read_bytes())
    registered = {row["id"] for row, _, _ in phase16.phase_entries(plan)}
    if receipt["status"] != "COMPLETE" or set(receipt["done_ids"]) != registered:
        raise ValueError("Incomplete preceding step-16 stage")
    for parent in PARENTS:
        for arm in ARMS:
            cell = f"A_TIES/{parent}/r1/{arm}"
            task = f"train/{cell}/16"
            commit = run / "paths" / cell / "step-016/COMMIT.json"
            marker = json.loads((run / "queue/done" / queue.key(task)).read_bytes())
            if (marker["id"] != task or Path(marker["receipt"]) != commit
                    or marker["sha256"] != queue.validate_receipt(commit)
                    or not commit.with_name("state.pt").is_file()):
                raise ValueError(f"Missing or changed predecessor checkpoint for {task}")


def finish(run, rows):
    from sr_rule_speed.phase24_results import write_report

    path = run / "phase24/COMPLETE.json"
    with queue.take_lock(path.with_name("report.lock"), blocking=True):
        if path.exists():
            return
        report = write_report(run)
        queue.write_json(path, dict(status="COMPLETE", train_segments=24,
            main_shards=48, main_endpoints=6, report=str(report.relative_to(run)),
            done_ids=sorted(row["id"] for row, _, _ in rows)), freeze=True)


def drain(run):
    run = run.resolve()
    q = run / "queue"
    plan = json.loads((q / "plan.json").read_bytes())
    check_predecessors(run, plan)
    rows = phase_entries(run, plan)
    tags = {tag for _, tag, _ in rows}
    cards = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(cards) != 2 or not all(cards) or len(set(cards)) != 2:
        raise ValueError("Phase worker requires two distinct Slurm-visible GPUs")
    job = os.environ["SLURM_JOB_ID"]
    active = {}
    stopping = []
    for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda number, frame: stopping.append(number))

    def heartbeat():
        queue.write_json(q / "workers" / f"{job}.json", dict(
            job=job, host=socket.gethostname(), time=time.time(), phase="A_TIES_r1_step24",
            active=[dict(id=c.row["id"], pid=c.process.pid, gpus=c.cards) for c in active.values()]))

    last_publish = float("-inf")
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
                    # Training segments fan out to eight independent evaluation
                    # shards. Keep capacity when a healthy training chain can
                    # still unlock them, even if all ready work is currently held.
                    if failed or not any(r["id"].startswith("train/") and k not in done
                                         for r, k, _ in rows):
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
    parser.add_argument("--run", type=Path, required=True)
    run = parser.parse_args().run.resolve()
    activation.check_phase8_request(run)
    campaign.check(run)
    raise SystemExit(drain(run))
