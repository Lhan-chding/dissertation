"""One shared queue, one worker per Slurm allocation, one fresh interpreter per task."""

from __future__ import annotations

import fcntl
import os
import signal
import socket
import subprocess
import sys
import time
from collections import Counter

from .common import RUN, read, require, save, sha
from .registry import Q, state_path
from .scheduling import priority_group, scoped_jobs


def run_task(job):
    op = job["op"]
    if op in {"replay", "train", "restore"}:
        from . import train

        if op == "replay":
            proof = train.replay(*job["args"])
            require(
                proof["status"] == "EXACT"
                and (job["args"] != ["A", "b0", "M50"] or proof["restart"]["identical"]),
                "First update or restart differs",
            )
            return proof
        if op == "restore":
            return {"state": str(train.restore(*job["args"]))}
        marker = train.segment(*job["args"])
        require(marker["step"] == job["args"][-1], "Uncommitted segment")
        return marker
    key = job["state"]
    path = RUN / "mechanism/e1" / key / "state.pt" if isinstance(key, str) else state_path(*key)
    row = job["row"]
    if op == "eval":
        from . import evaluate

        receipt = evaluate.execute(row, path, job["shard"], job["shards"])
        require(receipt["count"] * job["shards"] == int(row["answers"]), "Incomplete shard")
        return receipt
    from . import mechanism

    result = {"update": mechanism.update, "e0": mechanism.e0, "e1": mechanism.e1}[op](row, path)
    return {k: v for k, v in result.items() if k not in ("rows", "paired", "groups")}


def names(sub):
    return {p.stem for p in (Q / sub).glob("*.json")}


def priority(item, lane):
    name, unit = item
    op = unit["op"]
    if op == "replay":
        return (
            0,
            [
                "A_b0_M50",
                "B_b1_M50",
                "A_b1_M50",
                "B_b0_M50",
                "B_b1_MZERO_L",
                "A_b0_MZERO_L",
                "A_b1_MZERO_L",
                "B_b0_MZERO_L",
            ].index(name[7:]),
        )
    # Two training lanes and one flexible lane. Finish paths to unlock their endpoints.
    order = ("restore", "update", "train") if lane == 2 else ("train", "restore", "update")
    if unit["cards"] == 2:
        if op == "train":
            arm, _, step = unit["args"]
            rank = ["P_ON", "P_OFF", "F33", "F61", "F06"]
            label = arm.split("_", 2)[2]
            if unit["phase"] in ("P3", "P4"):
                # First unlock both F62 continuations. The flexible lane then
                # builds their matched 48-step controls while the others scan.
                scans = ["D25", "D00", "D100", "I25", "I75", "I00"]
                controls = ["A_M50_48", "A_MZERO_L_48"]
                rank = ["F62", "F62_48"]
                rank.extend(controls + scans if lane == 2 else scans + controls)
                rank.extend(["B_M50_48", "B_F61_48"])
                key = f"{arm[0]}_{label}" if label.endswith("_48") and label != "F62_48" else label
                return (1, order.index(op), "P3", rank.index(key), -step, arm)
            return (
                1,
                order.index(op),
                unit["phase"],
                -step,
                rank.index(label) if label in rank else 5,
                arm,
            )
        if op == "restore":
            return (1, order.index(op), unit["args"][-1], name)
        return (1, order.index(op), unit["row"]["branch"] != "TRUE", name)
    panel = unit["row"].get("panel", op)
    rank = ["MAIN2", "DEV", "e0", "BRIDGE_96", "BRIDGE_32", "ALIAS", "MAP_ONLY", "e1", "E1_FREE"]
    group = priority_group(unit)
    # The single-card allocation starts with E1. Paired allocations work through
    # each H2 stratum for both parents. All lanes backfill from the other queue.
    if lane == 3 and group <= 2:
        group = {0: 2, 1: 0, 2: 1}[group]
    # Prioritize complete independent comparisons over bridge diagnostics.
    return (2, group, rank.index(panel), unit["phase"], unit.get("shard", 0), name)


def candidates(ordered, done, failed, n, lane):
    replay = {k for k, j in ordered if j["op"] == "replay"}
    ready = replay <= done
    for name, j in ordered:
        if name in done or name in failed or j["cards"] > n or not set(j["deps"]) <= done:
            continue
        if not ready and name not in replay:
            # The seventh card can independently evaluate immutable historical
            # MAIN2 checkpoints, but only after that exact lineage passed replay.
            if lane != 3 or j["op"] != "eval" or j["row"]["panel"] != "MAIN2":
                continue
            task, parent, arm, step = j["state"]
            proof = f"replay-{task}_{parent}_{arm}"
            if step != 24 or proof not in replay or proof not in done:
                continue
        yield name, j


def route_retries(eligible, host):
    """Prefer a different host for a retry without stranding work on a lone worker."""
    items = list(eligible)
    pending = {name for name, _ in items}
    previous = {}
    now = time.time()
    for path in sorted((Q / "failures").glob("*.json")):
        name = path.name.rsplit(".", 2)[0]
        if name in pending:
            previous[name] = read(path)

    def rank(item):
        name, unit = item
        last = previous.get(name, {})
        # Keep paired slots available for paired work. Preserve the ordinary
        # order within each class, including all replay and phase gates.
        priority = 0
        if last.get("host"):
            local = last["host"] == host
            priority = 1 if local and now - last["end"] < 5400 else -1
        return -unit["cards"], priority

    return sorted(items, key=rank) if previous else items


def claim(name, unit, cards):
    lock = (Q / "locks" / name).open("a+")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    if any((Q / sub / (name + ".json")).exists() for sub in ("done", "failed")):
        lock.close()
        return None
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(cards))
    start = time.time()
    log = Q / "logs" / f"{name}-{int(start)}.log"
    with log.open("a") as stream:
        proc = subprocess.Popen(
            [sys.executable, "-u", "-B", "-m", "sr_rule_feedback.dispatch", name],
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            pass_fds=(lock.fileno(),),
        )
    print("START", name, cards, log, flush=True)
    return proc, lock, cards, start, log


def collect(active, stopping):
    for name, (proc, lock, _, start, log) in list(active.items()):
        rc = proc.poll()
        if rc is None:
            continue
        complete = (Q / "done" / f"{name}.json").exists()
        if not complete and not stopping:
            proof = dict(
                task=name,
                rc=rc,
                log=str(log),
                start=start,
                end=time.time(),
                job=os.environ["SLURM_JOB_ID"],
                host=socket.gethostname(),
            )
            save(Q / "failures" / f"{name}.{time.time_ns()}.json", proof)
            if len(list((Q / "failures").glob(f"{name}.*.json"))) >= 2:
                save(Q / "failed" / f"{name}.json", proof)
        print("DONE" if complete else "INTERRUPTED" if stopping else "ERROR", name, rc, flush=True)
        lock.close()
        del active[name]


def worker(jobs):
    scoped = scoped_jobs(jobs, RUN)
    policy = "H2_E1" if scoped is not jobs else "full"
    jobs = scoped
    lane = int(os.environ["SLURM_JOB_NAME"].split("-")[-1])
    job_id = os.environ["SLURM_JOB_ID"]
    cards = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    require(
        len(cards) == len(set(cards)) == (1 if lane == 3 else 2) and all(cards), "GPU assignment"
    )
    order = sorted(jobs.items(), key=lambda item: priority(item, lane))
    active, stopping = {}, []
    for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda number, frame: stopping.append(number))
    heartbeat = Q / "workers" / f"{job_id}.json"
    device = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
    ).splitlines()
    last = 0
    from .continuation import maintain, requeue

    try:
        while not stopping:
            collect(active, False)
            free = [c for c in cards if all(c not in a[2] for a in active.values())]
            now = time.time()
            if free:
                done, failed = names("done") & jobs.keys(), names("failed") & jobs.keys()
                maintain(jobs, done, failed)
                eligible = candidates(order, done, failed, len(free), lane)
                for name, unit in route_retries(eligible, socket.gethostname()):
                    if unit["cards"] > len(free):
                        continue
                    group = free[: unit["cards"]]
                    task = claim(name, unit, group)
                    if task:
                        active[name] = task
                        free = free[len(group) :]
                        last = 0
                    if not free:
                        break
                if not active:
                    print(
                        "No unclaimed work",
                        len(done),
                        "complete,",
                        len(failed),
                        "failed",
                        flush=True,
                    )
                    break
            if now - last > 50:
                save(
                    heartbeat,
                    dict(
                        time=now,
                        job=job_id,
                        policy=policy,
                        host=socket.gethostname(),
                        device=device,
                        active={
                            k: dict(pid=p.pid, cards=c, start=s, log=str(log))
                            for k, (p, _, c, s, log) in active.items()
                        },
                    ),
                )
                last = now
            time.sleep(5)
    finally:
        for proc, *_ in active.values():
            if proc.poll() is None:
                proc.terminate()
        for proc, *_ in active.values():
            try:
                proc.wait(30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        collect(active, True)
        save(heartbeat, dict(time=time.time(), job=job_id, active={}, stopped=True))
    if signal.SIGUSR1 in stopping:
        requeue(job_id, "walltime")


def main():
    freeze = read(RUN / "DESIGN_FREEZE.json")
    plan = Q / "plan.json"
    action = sys.argv[1]
    jobs = read(plan)
    if action == "worker":
        require(sha(plan) == freeze["inputs"]["queue/plan.json"], "Queue has changed")
        try:
            worker(jobs)
        except (OSError, subprocess.SubprocessError) as error:
            from .continuation import requeue

            print("Controller error", repr(error), flush=True)
            requeue(os.environ["SLURM_JOB_ID"], "controller")
    elif action == "status":
        done = names("done")
        print(Counter(jobs[k]["op"] for k in done), "failed", names("failed"))
    else:
        unit = jobs[action]
        if (RUN / "SCHEDULING.json").exists() and unit["cards"] == 1:
            from .transition import ensure

            try:
                ensure()
            except (OSError, ValueError) as error:
                print("Transition deferred", repr(error), flush=True)
        start = time.time()
        result = run_task(unit)
        save(
            Q / "done" / f"{action}.json",
            dict(
                task=action,
                start=start,
                end=time.time(),
                job=os.environ["SLURM_JOB_ID"],
                host=socket.gethostname(),
                result=result,
            ),
            immutable=True,
        )


if __name__ == "__main__":
    main()
