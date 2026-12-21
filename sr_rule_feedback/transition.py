"""Temporary CPU-only lock coordinator for allocations that cached the old queue order."""

import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

from .common import RUN, read, require, save
from .registry import Q
from .scheduling import priority_group, scoped_jobs


def reservations(jobs, remaining, deferred):
    # Leave enough independent work for every card even as a priority class drains.
    core = {k for k in remaining if priority_group(jobs[k]) < 3}
    if len(core) >= 8:
        return remaining - core
    normal = {k for k in remaining if priority_group(jobs[k]) == 3}
    if len(normal) >= 8:
        return remaining - core - normal
    return remaining & deferred


def reserve(held, wanted, folder):
    for key in held.keys() - wanted:
        held.pop(key).close()
    for key in sorted(wanted - held.keys()):
        handle = (folder / key).open("a+")
        try:
            fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()  # Never preempt an in-flight shard.
        else:
            held[key] = handle


def legacy_workers(policy):
    live = []
    for job in policy["legacy_workers"]:
        require(job.isdecimal(), "Invalid worker ID")
        worker = read(Q / "workers" / (job + ".json"))
        if (
            not worker.get("stopped")
            and worker.get("policy") != "H2_E1"
            and time.time() - worker["time"] < 300
        ):
            live.append(job)
    return live


def ensure():
    """One CPU helper per allocation during handover, independent of the SSH client."""
    job = os.environ["SLURM_JOB_ID"]
    require(job.isdecimal(), "Invalid allocation")
    with (Q / f"transition-{job}.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if not legacy_workers(read(RUN / "SCHEDULING.json")):
            return
        with (Q / "logs" / f"transition-{job}.log").open("a") as log:
            # Only the leadership lock survives exec. Never inherit a task lock.
            subprocess.Popen(
                [sys.executable, "-B", "-m", "sr_rule_feedback.transition", str(os.getppid())],
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                pass_fds=(lock.fileno(),),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )


def main():
    jobs = read(Q / "plan.json")
    deferred = jobs.keys() - scoped_jobs(jobs, RUN).keys()
    policy = read(RUN / "SCHEDULING.json")
    require(deferred and policy["legacy_workers"], "No transition needed")
    controller = Path("/proc") / str(int(sys.argv[1]))
    held = {}
    marker = Q / f"transition-{os.environ['SLURM_JOB_ID']}.json"
    try:
        while controller.exists():
            ids = legacy_workers(policy)
            if not ids:
                break
            remaining = {k for k, j in jobs.items() if j["phase"] <= "P2" and j["cards"] == 1}
            for sub in ("done", "failed"):
                remaining.difference_update(p.stem for p in (Q / sub).glob("*.json"))
            reserve(held, reservations(jobs, remaining, deferred), Q / "locks")
            save(marker, dict(time=time.time(), legacy=sorted(ids), reserved=len(held)))
            time.sleep(45)
    finally:
        reserve(held, set(), Q / "locks")
        save(marker, dict(time=time.time(), stopped=True, reserved=0))


if __name__ == "__main__":
    main()
