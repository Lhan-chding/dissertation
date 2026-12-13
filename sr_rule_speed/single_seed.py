"""Execute the original A/B matrix for replicate one and its complete E0/E1 study."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from sr_rule_mechanism.runtime import campaign, queue
from sr_rule_speed import activation, phase8


def selected(task):
    parts = task.split("/")
    op = parts[0]
    if op in ("train", "evaluate"):
        return parts[3] == "r1" or (op == "evaluate" and parts[3:] == ["r0", "START", "00"])
    if op == "probe" and parts[1] == "new":
        return parts[-1] == "START" or parts[4] == "r1"
    return op == "e1" or (op == "probe" and parts[1] in ("legacy", "post"))


def entries(run, plan):
    rows = [row for row in plan if selected(row["id"])]
    counts = Counter(row["id"].split("/")[0] for row in rows)
    if counts != {"train":192, "evaluate":68, "probe":128, "e1":84}:
        raise ValueError(f"Incomplete single-seed matrix: {dict(counts)}")
    queue.validate(rows)
    return [(row, queue.key(row["id"]), {queue.key(dep) for dep in row["deps"]}) for row in rows]


def needs_main_reuse(task):
    parts = task.split("/")
    return (parts[:2] == ["evaluate", "A_TIES"] and parts[-1] == "24"
            and parts[-2] in ("C100", "M50", "MZERO_L"))


def lane_order(rows, name):
    # Keep each start's two primary B endpoints adjacent. A busy task's lock
    # lets another GPU take the next endpoint or resume its usual lane.
    primary = (
        "evaluate/B_VALUES/b0/r1/C100/24",
        "evaluate/B_VALUES/b0/r1/M50/24",
        "evaluate/B_VALUES/b1/r1/C100/24",
        "evaluate/B_VALUES/b1/r1/M50/24",
    )
    if name.endswith("-extra-0"):
        order = ("evaluate", "probe", "train", "e1")
    elif name.endswith("-1"):
        order = ("e1", "train", "probe", "evaluate")
    else:
        order = ("train", "e1", "probe", "evaluate")

    def priority(entry):
        task_id = entry[0]["id"]
        if task_id in primary:
            return -1, primary.index(task_id)
        task = task_id.split("/")
        # Complete chains to unlock checkpoints. Finish collecting evidence from
        # any early E1 failure without waiting for the formal training matrix.
        return order.index(task[0]), -int(task[-1]) if task[0] == "train" else 0

    return sorted(rows, key=priority)


def finish(run, rows):
    target = run / "single_seed/GPU_COMPLETE.json"
    with queue.take_lock(target.with_name("finish.lock"), blocking=True):
        if target.exists():
            return
        for row, tag, _ in rows:
            marker = json.loads((run / "queue/done" / tag).read_bytes())
            path = run / row["receipt"]
            if (marker["id"] != row["id"] or Path(marker["receipt"]) != path
                    or marker["sha256"] != queue.validate_receipt(path)):
                raise ValueError(f"Missing or changed completion receipt for {row['id']}")
        queue.write_json(target, dict(status="COMPLETE", replicate=1, train_seed=2026120711,
            done_ids=sorted(row["id"] for row, _, _ in rows)), freeze=True)


def submit_results_if_ready(run):
    folder = run / "single_seed"
    if not (folder / "GPU_COMPLETE.json").is_file():
        return
    marker = folder / "delivery_submission.json"
    with queue.take_lock(folder / "delivery_submission.lock", blocking=True):
        if marker.exists() or (folder / "COMPLETE.json").exists():
            return
        name = "lhan-result-r1"
        active = subprocess.check_output(
            ["squeue", "--me", "-h", "-n", name, "-o", "%i|%Z"], text=True)
        jobs = [line.split("|", 1)[0] for line in active.splitlines()
                if line.endswith("|" + str(run.parent))]
        if len(jobs) > 1:
            raise RuntimeError("Multiple active single-seed report jobs")
        if jobs:
            job = jobs[0]
        else:
            profile = json.loads((run / "queue/submit_profile.json").read_bytes())
            command = ["sbatch", "--parsable", "--job-name=" + name,
                       "--account=" + profile["account"], "--qos=" + profile["qos"],
                       "--partition=" + profile["partition"], "--chdir=" + str(run.parent),
                       "--output=" + str(run / "queue/logs/single-delivery-%j.log"),
                       str(run.parent / "sr_rule_speed/single_delivery.sh"), sys.executable, str(run)]
            result = subprocess.run(command, text=True, capture_output=True)
            if result.returncode:
                # A full per-user submission quota can include this final worker.
                # Finish on its allocated CPU instead of losing the report.
                print(result.stderr, file=sys.stderr, flush=True)
                subprocess.run(["bash", *command[-3:]], cwd=run.parent, check=True)
                return
            job = result.stdout.strip().split(";")[0]
            if not job.isdecimal():
                raise RuntimeError(f"Unrecognized sbatch job ID: {job}")
        queue.write_json(marker, dict(job=job, name=name), freeze=True)


def drain(run):
    run = run.resolve()
    q = run / "queue"
    rows = entries(run, json.loads((q / "plan.json").read_bytes()))
    rows = lane_order(rows, os.environ["SLURM_JOB_NAME"])
    pre_import = [entry for entry in rows if not needs_main_reuse(entry[0]["id"])]
    tags = {tag for _, tag, _ in rows}
    cards = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    allowed_counts = (1, 2) if os.environ["SLURM_JOB_NAME"].endswith("-extra-0") else (2,)
    if len(cards) not in allowed_counts or not all(cards) or len(set(cards)) != len(cards):
        raise ValueError("Unexpected GPU allocation for this single-seed worker")
    eligible_tags = {tag for row, tag, _ in rows if row.get("gpus", 2) <= len(cards)}
    job = os.environ["SLURM_JOB_ID"]
    active = {}
    stopping = []
    for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda number, frame: stopping.append(number))

    def heartbeat():
        queue.write_json(q / "workers" / f"{job}.json", dict(
            job=job, host=socket.gethostname(), time=time.time(), phase="single_seed",
            active=[dict(id=c.row["id"], pid=c.process.pid, gpus=c.cards) for c in active.values()]))

    last = float("-inf")
    try:
        while not stopping:
            changed = phase8.collect(q, run, active, job)
            free = [gpu for gpu in cards if all(gpu not in c.cards for c in active.values())]
            if free and not stopping:
                done = queue.names(q / "done")
                failed = tags & queue.names(q / "failed")
                if tags <= done:
                    finish(run, rows)
                    return 0
                count = len(active)
                imported = (run / "single_seed/MAIN_REUSE.json").is_file()
                phase8.claim(q, rows if imported else pre_import, done, failed, active, free, job)
                changed |= len(active) != count
                if not active and imported:
                    # An unfinished predecessor can unlock more work for this
                    # pair. When only busy terminal tasks remain, release it.
                    if failed or eligible_tags <= done or all(deps <= done for _, tag, deps in rows if tag not in done):
                        return int(bool(failed))
            if changed or time.monotonic() - last >= 30:
                heartbeat()
                last = time.monotonic()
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
    status = drain(run)
    if status == 0:
        submit_results_if_ready(run)
    raise SystemExit(status)
