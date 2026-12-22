"""Scheduler housekeeping only. Never rewrite a scientific input, receipt, or checkpoint."""

from __future__ import annotations

import fcntl
import os
import subprocess
import time

from .common import RUN, read, save
from .progress import schedule, update
from .registry import Q
from .submit import submit


def blocked_units(jobs, failed):
    """Permanent technical failures block their descendants only."""
    blocked = set(failed)
    while True:
        more = {k for k, j in jobs.items() if blocked.intersection(j["deps"])} - blocked
        if not more:
            return blocked
        blocked.update(more)


def snapshot(jobs, done, failed):
    incomplete = jobs.keys() - done
    replay = {k for k in incomplete if jobs[k]["op"] == "replay"}
    blocked = blocked_units(jobs, failed) if failed else set()
    # The replay gate protects all downstream scientific work.
    if replay:
        return False, False, replay - blocked, blocked
    early = {k for k in incomplete if jobs[k]["phase"] <= "P2"}
    later = not (early - blocked)
    # P2 is a reporting milestone. Independent training and its downstream
    # measurements can run while earlier diagnostics are still in flight.
    remaining = incomplete - blocked
    ready = {k for k in remaining if set(jobs[k]["deps"]) <= done}
    return True, later, ready, blocked


def maintain(jobs, done, failed):
    """Elect one live worker. Replenish missing allocations without creating standby GPU jobs."""
    passed, later, ready, blocked = snapshot(jobs, done, failed)
    stage = "P0" if not passed else "P2" if not later else "P4"
    settled = not ready
    event = dict(stage=stage, failed=sorted(failed), settled=settled)
    now = time.time()
    try:
        with (Q / "coordination.lock").open("a+") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return later
            marker = Q / "coordination.json"
            prior = read(marker) if marker.exists() else {}
            changed = event != prior.get("event")
            if not changed and now - prior["time"] < 300:
                return later
            save(marker, dict(event=event, time=now, worker=os.environ["SLURM_JOB_ID"]))
            if passed and later:
                early = [k for k, j in jobs.items() if j["phase"] <= "P2"]
                status = RUN / "P2_STATUS.json"
                if not status.exists():
                    count = sum(2 for k in early if jobs[k]["op"] == "train" and k in done)
                    save(
                        status,
                        dict(
                            complete=sum(k in done for k in early),
                            planned=len(early),
                            updates=count,
                            answers=count * 128,
                            time=now,
                            blocked=sorted(blocked.intersection(early)),
                        ),
                        immutable=True,
                    )
                if not (RUN / "P2_DELIVERY.json").exists():
                    schedule("P2")
            if settled and (passed or blocked):
                if blocked:
                    save(
                        RUN / "BLOCKED.json",
                        dict(time=now, failed=sorted(failed), blocked=sorted(blocked)),
                    )
                elif jobs.keys() <= done:
                    schedule("SCOPED" if (RUN / "SCHEDULING.json").exists() else "FINAL")
            # Only ask Slurm for a full pool if enough work is immediately runnable.
            # In particular, a lone unclaimed replay cannot use three allocations.
            elif (passed and len(ready) >= 8) or (not passed and len(ready) >= 3 and not changed):
                submit(full=passed)
            update(jobs, done, failed, force=changed)
    except (OSError, ValueError, subprocess.SubprocessError) as err:
        # A report or Slurm accounting outage must not stop an otherwise healthy worker.
        print("Housekeeping deferred", repr(err), flush=True)
    return later


def requeue(job, reason):
    """Bound repeated controller failures and retry transient Slurm RPC failures."""
    marker = Q / "restarts" / f"{job}.json"
    recent = read(marker) if marker.exists() else []
    now = time.time()
    recent = [r for r in recent if now - r["time"] < 3600]
    if reason != "walltime" and len(recent) >= 2:
        raise RuntimeError("Controller restart limit reached within one hour")
    save(marker, recent + [dict(reason=reason, time=now)])
    for delay in (0, 5, 15):
        if delay:
            time.sleep(delay)
        reply = subprocess.run(["scontrol", "requeue", job], capture_output=True, text=True)
        if not reply.returncode:
            return
        print("Requeue failed", reply.stderr, flush=True)
    raise RuntimeError("Slurm did not acknowledge requeue")
