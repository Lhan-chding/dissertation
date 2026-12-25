"""Short-lived priority overlay for workers that already cached their queue order."""

import fcntl
import os
import subprocess
import sys
import time
from pathlib import Path

from .common import RUN, read, require, save
from .dispatch import priority
from .registry import Q
from .scheduling import scoped_jobs
from .transition import reserve

REQUEST = Q / "morning.json"


def targets():
    train = []
    evaluate = []

    def pair(parent, step):
        for arm in ("I25", "I75"):
            train.append(f"train-A_{parent}_{arm}-{step:02}")
            if step in (2, 8, 16):
                evaluate.append(f"eval-DEV-A_{parent}_{arm}-{step:02}-0")

    def dose(parent, step):
        train.append(f"train-A_{parent}_D100-{step:02}")
        if step in (2, 8, 16):
            evaluate.append(f"eval-DEV-A_{parent}_D100-{step:02}-0")

    evaluate.extend(["eval-DEV-A_b0_MZERO_L_48-48-0", "eval-MAIN2-A_b0_MZERO_L_48-48-0"])
    dose("b0", 8)
    pair("b0", 2)
    dose("b1", 2)
    pair("b1", 2)
    for step in (4, 6, 8):
        pair("b0", step)
    for step in (4, 6, 8):
        dose("b1", step)
        pair("b1", step)
    for step in (10, 12, 14, 16):
        dose("b0", step)
    for step in (10, 12, 14, 16):
        dose("b1", step)
    for step in (10, 12, 14, 16):
        for parent in ("b0", "b1"):
            pair(parent, step)
    evaluate.extend(["eval-DEV-A_b1_MZERO_L_48-48-0", "eval-MAIN2-A_b1_MZERO_L_48-48-0"])
    for i in range(1, 4):
        evaluate.extend(f"eval-MAIN2-A_{p}_MZERO_L_48-48-{i}" for p in ("b0", "b1"))
    return {2: train, 1: evaluate}


def reservations(jobs, order, done, failed, busy):
    """Leave a wave of unclaimed work open; never take a lock from an owner."""
    wanted, next_up = set(), {}
    excluded = done | failed | busy
    for cards, keys in order.items():
        ready = [k for k in keys if k not in excluded and set(jobs[k]["deps"]) <= done]
        # Two training pairs can finish together. Single-card evaluators should
        # take short DEV measurements before the next long MAIN2 shard.
        wave = ready[:cards]
        if cards == 2 and len(ready) > 1:
            # A cached worker may otherwise always prefer I25 over I75.
            # Leave a second choice only if it cannot overtake the first.
            first = ready[0]
            wave = [first]
            for k in ready[1:]:
                if all(
                    priority((first, jobs[first]), lane) < priority((k, jobs[k]), lane)
                    for lane in (0, 2)
                ):
                    wave.append(k)
                    break
        # Keep one lane available for newly unlocked DEV endpoints. Backfill
        # with short DEV shards while another MAIN2 shard is being generated.
        dev_only = (
            cards == 1
            and wave
            and wave[0].startswith("eval-MAIN2-")
            and any(k.startswith("eval-MAIN2-") for k in busy)
            and any(
                j["op"] == "eval"
                and j["row"]["panel"] == "DEV"
                and k not in excluded
                and set(j["deps"]) <= done
                for k, j in jobs.items()
            )
        )
        if dev_only:
            wave = [k for k in ready if k.startswith("eval-DEV-")][:1]
        next_up[cards] = wave
        if not wave and not dev_only:
            continue
        for k, j in jobs.items():
            if j["cards"] != cards or k in done or k in failed or k in wave or k in busy:
                continue
            if dev_only and not wave and j["op"] == "eval" and j["row"]["panel"] == "DEV":
                continue
            if j["op"] == "train" or (j["op"] == "eval" and j["row"]["panel"] in ("MAIN2", "DEV")):
                wanted.add(k)
    return wanted, next_up


def launch():
    """A fresh child can restore priority if an earlier controller was preempted."""
    if not REQUEST.is_file() or time.time() >= read(REQUEST)["until"]:
        return
    with (Q / "morning.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        with (Q / "logs/morning.log").open("a") as log:
            subprocess.Popen(
                [sys.executable, "-B", "-m", "sr_rule_feedback.morning", str(os.getppid())],
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=""),
                pass_fds=(lock.fileno(),),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
            )


def run(owner=None):
    jobs = scoped_jobs(read(Q / "plan.json"), RUN)
    order = targets()
    keys = set(order[1] + order[2])
    require(all(jobs[k]["cards"] == c for c, wave in order.items() for k in wave), "Wrong plan")
    until = read(REQUEST)["until"]
    require(until <= time.time() + 12 * 3600, "Priority window exceeds one night")
    marker = Q / "morning-status.json"
    held, previous, last = {}, None, 0
    job = os.environ["SLURM_JOB_ID"]
    changed = None
    done = {p.stem for p in (Q / "done").glob("*.json")}
    remaining = {k: j for k, j in jobs.items() if k not in done}
    try:
        while time.time() < until and REQUEST.is_file() and (owner is None or owner.exists()):
            stamp = (Q / "done").stat().st_mtime_ns
            if stamp != changed:
                done.update(p.stem for p in (Q / "done").glob("*.json"))
                changed = stamp
            failed = {p.stem for p in (Q / "failed").glob("*.json")}
            # Only examine ready priority slots, using the same lock protocol as claim().
            busy = set()
            for k in keys - done - failed - held.keys():
                if not set(jobs[k]["deps"]) <= done:
                    continue
                with (Q / "locks" / k).open("a+") as f:
                    try:
                        fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                    except BlockingIOError:
                        busy.add(k)
            wanted, upcoming = reservations(remaining, order, done, failed, busy)
            reserve(held, wanted, Q / "locks")
            state = (upcoming, sorted(busy), len(held))
            if state != previous or time.time() - last >= 60:
                last = time.time()
                save(
                    marker,
                    dict(
                        time=last,
                        job=job,
                        until=until,
                        next=upcoming,
                        active=sorted(busy),
                        reserved=len(held),
                        stopped=False,
                    ),
                )
                if state != previous:
                    print(job, state, flush=True)
                previous = state
            if not (keys - done - failed):
                break
            time.sleep(4)
    finally:
        reserve(held, set(), Q / "locks")
        save(marker, dict(time=time.time(), job=job, reserved=0, stopped=True))


if __name__ == "__main__":
    if sys.argv[1] == "standalone":
        with (Q / "morning.lock").open("a+") as leader:
            fcntl.flock(leader, fcntl.LOCK_EX)
            run()
    else:
        run(Path("/proc") / str(int(sys.argv[1])))
