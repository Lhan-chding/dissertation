"""Run only the six registered A_TIES paths through step eight and their DEV endpoints."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import time
import uuid

from sr_rule_mechanism.runtime import campaign, queue
from sr_rule_speed.phase8_results import write_report


def phase_entries(plan):
    """Select complete, dependency-closed chains from the immutable full plan."""
    by_id = {row["id"]: row for row in plan}
    rows = []
    for parent in ("b0", "b1"):
        for arm in ("C100", "M50", "MZERO_L"):
            cell = f"A_TIES/{parent}/r1/{arm}"
            prior = None
            for kind, step in [("train", s) for s in (2, 4, 6, 8)] + [("evaluate", 8)]:
                name = f"{kind}/{cell}/{step:02d}"
                row = by_id[name]
                if row["deps"] != ([prior] if prior else []) or row.get("gpus", 2) != (2 if kind == "train" else 1):
                    raise ValueError(f"Unexpected registered phase dependency or GPU count for {name}")
                rows.append((row, queue.key(name), {queue.key(prior)} if prior else set()))
                prior = name
    # Independent workers first finish advanced chains. Once fewer than three
    # train chains are claimable, a free pair can serve up to two DEV endpoints.
    return sorted(rows, key=lambda item: (
        item[0]["id"].startswith("evaluate/"), -int(item[0]["id"].rsplit("/", 1)[1])))


@dataclass
class Child:
    process: subprocess.Popen
    lock: object
    cards: list
    row: dict
    attempt: int


def claim(q, rows, done, failed, active, free, job):
    for row, tag, deps in rows:
        size = row.get("gpus", 2)
        if size > len(free) or tag in active or tag in done or tag in failed or not deps <= done:
            continue
        lock = queue.take_lock(q / "locks" / tag)
        if lock is None:
            continue
        try:
            if (q / "done" / tag).exists() or (q / "failed" / tag).exists():
                continue
            devices = free[:size]
            attempt = len(queue.names(q / "errors" / tag)) + 1
            log = q / "logs" / f"{tag}.{job}.{uuid.uuid4().hex}.log"
            with log.open("xb") as stream:
                proc = subprocess.Popen(row["argv"], stdout=stream, stderr=subprocess.STDOUT,
                                        env={**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(devices)},
                                        start_new_session=True, pass_fds=(lock.fileno(),))
            active[tag] = Child(proc, lock, devices, row, attempt)
            del free[:size]
            if not free:
                break
        finally:
            if tag not in active:
                lock.close()


def collect(q, run, active, job):
    changed = False
    for tag, child in list(active.items()):
        rc = child.process.poll()
        if rc is None:
            continue
        row = child.row
        receipt = run / row["receipt"]
        try:
            if rc:
                raise RuntimeError(f"Worker exited {rc}")
            digest = queue.validate_receipt(receipt)
        except (OSError, ValueError, RuntimeError) as exc:
            error = dict(id=row["id"], job=job, time=time.time(), attempt=child.attempt, error=str(exc))
            queue.write_json(q / "errors" / tag / str(child.attempt), error)
            if child.attempt >= 2:
                queue.write_json(q / "failed" / tag, error)
        else:
            queue.write_json(q / "done" / tag, dict(id=row["id"], receipt=str(receipt), sha256=digest, job=job))
        child.lock.close()
        del active[tag]
        changed = True
    return changed


def stop_children(active):
    def send(child, sig):
        try:
            os.killpg(child.process.pid, sig)
        except ProcessLookupError:
            pass
    for child in active.values():
        if child.process.poll() is None:
            send(child, signal.SIGTERM)
    deadline = time.monotonic() + 20
    for child in active.values():
        try:
            child.process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            send(child, signal.SIGKILL)
            child.process.wait()
        child.lock.close()
    active.clear()


def drain(run):
    run = run.resolve()
    q = run / "queue"
    plan = json.loads((q / "plan.json").read_text())
    rows = phase_entries(plan)
    tags = {tag for _, tag, _ in rows}
    cards = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(cards) != 2 or not all(cards) or len(set(cards)) != 2:
        raise ValueError("Phase worker requires two distinct Slurm-visible GPUs")
    job = os.environ["SLURM_JOB_ID"]
    active = {}
    stopping = []
    for sig in (signal.SIGUSR1, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda number, frame: stopping.append(number))
    last_publish = float("-inf")

    def heartbeat():
        queue.write_json(q / "workers" / f"{job}.json", dict(
            job=job, host=socket.gethostname(), time=time.time(), phase="A_TIES_r1_step08",
            active=[dict(id=c.row["id"], pid=c.process.pid, gpus=c.cards) for c in active.values()]))

    try:
        while not stopping:
            changed = collect(q, run, active, job)
            free = [gpu for gpu in cards if all(gpu not in c.cards for c in active.values())]
            if free:
                done = queue.names(q / "done")
                failed = tags & queue.names(q / "failed")
                if tags <= done:
                    with queue.take_lock(run / "phase8/report.lock", blocking=True):
                        report = write_report(run)
                        queue.write_json(run / "phase8/COMPLETE.json", dict(
                            status="COMPLETE", train_segments=24, dev_endpoints=6,
                            report=str(report.relative_to(run)),
                            done_ids=sorted(row["id"] for row, _, _ in rows)), freeze=True)
                    return 0
                count_before = len(active)
                claim(q, rows, done, failed, active, free, job)
                changed |= len(active) != count_before
                if not active:
                    # Every surviving ready chain is held by another worker. The
                    # chain is linear, so its holder can claim the next segment.
                    return int(bool(failed))
            if changed or time.monotonic() - last_publish >= 30:
                heartbeat()
                last_publish = time.monotonic()
            time.sleep(2)
    finally:
        stop_children(active)
        heartbeat()
    if signal.SIGUSR1 in stopping:
        subprocess.run(["scontrol", "requeue", job], check=True)
        return 0
    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    campaign.check(args.run.resolve())
    raise SystemExit(drain(args.run))
