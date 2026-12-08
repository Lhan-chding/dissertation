"""Shared-filesystem scheduler for the fixed SR-RULE GPU workload."""

import argparse
from collections import Counter
import csv
import fcntl
import hashlib
from itertools import zip_longest
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import warnings
import uuid


def write_json(path, value, *, freeze=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False).encode() + b"\n"
    if freeze and path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Conflicting frozen file: {path}")
        return
    temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}")
    with temp.open("xb") as file:
        file.write(data)
        file.flush()
        os.fsync(file.fileno())
    try:
        if freeze:
            try:
                os.link(temp, path)
            except FileExistsError:
                if path.read_bytes() != data:
                    raise ValueError(f"Conflicting frozen file: {path}")
        else:
            os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def key(name):
    return hashlib.sha256(name.encode()).hexdigest()


def validate(entries):
    deps = {row["id"]: set(row["deps"]) for row in entries}
    if not entries or len(deps) != len(entries):
        raise ValueError("Empty plan or duplicate task ID")
    if len({row["receipt"] for row in entries}) != len(entries):
        raise ValueError("Workers must publish distinct receipts")
    for row in entries:
        if not isinstance(row["argv"], list) or not row["argv"] or not all(isinstance(i, str) for i in row["argv"]):
            raise ValueError(f"Invalid argv: {row['id']}")
        if row.get("gpus", 2) not in (1, 2) or not deps[row["id"]] <= deps.keys():
            raise ValueError(f"Invalid resource or dependency: {row['id']}")
    pending = dict(deps)
    satisfied = set()
    while pending:
        ready = {name for name, predecessors in pending.items() if predecessors <= satisfied}
        if not ready:
            raise ValueError(f"Cyclic dependencies at {next(iter(pending))}")
        satisfied.update(ready)
        for name in ready:
            del pending[name]


def build_plan(run: Path, bundle: Path, bindings: Path, extras):
    run, bundle, bindings = (Path(p).resolve() for p in (run, bundle, bindings))
    queue = run / "queue"
    with (bundle / "config/run_matrix.csv").open() as file:
        paths = list(csv.DictReader(file))
    if len(paths) != 48:
        raise ValueError("Expected 48 formal paths")
    # Interleave levels of task, lineage, seed and arm within every two-update round.
    def order(row):
        parent = int(row["parent"][1:])
        rep = int(row["replicate"]) - 1
        arms = (["ALIGN", "PLACEBO", "C100", "M50", "MZERO_L"] if row["task"] == "A_TIES"
                else ["C100", "M50", "MZERO_L"])
        offset = (arms.index(row["arm"]) - parent - rep) % len(arms)
        return offset, rep, parent, row["task"]
    paths.sort(key=order)
    entries = []
    for last in range(2, 25, 2):
        for row in paths:
            task, parent, replicate, arm = (row[k] for k in ("task", "parent", "replicate", "arm"))
            rel = f"{task}/{parent}/r{replicate}/{arm}"
            prefix = f"train/{rel}"
            identity = f"{prefix}/{last:02d}"
            spec = queue / "specs" / (identity + ".json")
            write_json(spec, dict(bundle=str(bundle), bindings=str(bindings), run_root=str(run),
                                  task=task, parent=parent, replicate=int(replicate), arm=arm,
                                  first_step=last - 1, last_step=last), freeze=True)
            entries.append(dict(id=identity, deps=[f"{prefix}/{last-2:02d}"] if last > 2 else [],
                                argv=[sys.executable, "-m", "sr_rule_mechanism.runtime.training",
                                      "--job-json", str(spec)],
                                receipt=str(run / "paths" / rel / f"step-{last:03d}/COMMIT.json")))
    # Interleave previously frozen dependent operations with new training segments.
    # Both job slots can pick any ready item, including independent START work.
    entries = [row for pair in zip_longest(entries, extras) for row in pair if row is not None]
    validate(entries)
    plan = queue / "plan.json"
    write_json(plan, entries, freeze=True)
    return plan


def take_lock(path, *, blocking=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a+b")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
    except BlockingIOError:
        handle.close()
        return None
    return handle


def validate_receipt(path):
    data = path.read_bytes()
    result = json.loads(data)
    if not isinstance(result, dict) or not result or result.get("success") is False:
        raise ValueError(f"Invalid receipt {path}")
    if str(result.get("status", "")).upper() in {"FAIL", "FAILED", "ERROR", "TECHNICAL_PENDING"}:
        raise ValueError(f"Failed receipt {path}")
    return hashlib.sha256(data).hexdigest()


def names(directory):
    return set(os.listdir(directory)) if directory.exists() else set()


def progress(run, rows):
    q = run / "queue"
    lock = take_lock(q / "progress.lock")
    if lock is None:
        return
    with lock:
        done, failed = names(q / "done"), names(q / "failed")
        totals = Counter(row["id"].split("/")[0] for row, _, _ in rows)
        counts = Counter(row["id"].split("/")[0] for row, tag, _ in rows if tag in done)
        now = time.time()
        workers = []
        for path in sorted((q / "workers").glob("*.json")):
            worker = json.loads(path.read_text())
            if now - worker["time"] < 120 and worker["active"]:
                workers.append(worker)
        value = dict(time=now, tasks=len(rows), done=len(done), failed=len(failed),
                     ready_or_active=sum(tag not in done | failed and deps <= done for _, tag, deps in rows),
                     completed_by_operation=counts, assigned_by_operation=totals, workers=workers)
        write_json(run / "PROGRESS.json", value)
        lines = ["# SR-RULE execution progress", "",
                 f"Completed {len(done)} of {len(rows)} queue tasks. Technical failures: {len(failed)}.",
                 "", "| Operation | Completed | Assigned |", "|---|---:|---:|"]
        lines.extend(f"| {op} | {counts[op]} | {total} |" for op, total in sorted(totals.items()))
        lines.extend(["", "Active work", ""])
        for worker in workers:
            lines.extend(f"- Slurm {worker['job']}, GPUs {','.join(a['gpus'])}, {a['id']}"
                         for a in worker["active"])
        tmp = run / ".PROGRESS.md.tmp"
        tmp.write_text("\n".join(lines) + "\n")
        os.replace(tmp, run / "PROGRESS.md")
        return value


def drain(run, attempts=2):
    run = run.resolve()
    q = run / "queue"
    plan = json.loads((q / "plan.json").read_text())
    validate(plan)
    cards = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if len(cards) != 2 or "" in cards or len(set(cards)) != 2:
        raise RuntimeError("Worker requires exactly two distinct Slurm-visible GPU IDs")
    job = os.environ["SLURM_JOB_ID"]
    rows = [(row, key(row["id"]), {key(d) for d in row["deps"]}) for row in plan]
    (q / "logs").mkdir(exist_ok=True)
    lane = None
    if os.environ.get("SLURM_JOB_NAME") == "lhan-srrm-" + key(str(run))[:10] + "-1":
        from .campaign import speed_runtime
        lane = speed_runtime().ServerLane(rows)
    active = {}
    stopping = []
    for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda number, frame: stopping.append(number))
    last_heartbeat = 0
    try:
        while not stopping:
            completed = False
            for tag, (proc, lock, devices, row, attempt) in list(active.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                receipt = run / row["receipt"]
                try:
                    if rc != 0:
                        raise RuntimeError(f"Worker exited {rc}")
                    digest = validate_receipt(receipt)
                except (RuntimeError, OSError, ValueError) as error:
                    result = dict(id=row["id"], error=str(error), attempt=attempt, job=job, time=time.time())
                    write_json(q / "errors" / tag / str(attempt), result)
                    if attempt >= attempts:
                        write_json(q / "failed" / tag, result)
                else:
                    write_json(q / "done" / tag, dict(id=row["id"], receipt=str(receipt), sha256=digest, job=job))
                lock.close()
                del active[tag]
                completed = True
            free = [gpu for gpu in cards if all(gpu not in a[2] for a in active.values())]
            if free:
                done, failed = names(q / "done"), names(q / "failed")
                choices = lane.choices(q, done, failed, active, free) if lane else rows
                for row, tag, deps in choices:
                    count = row.get("gpus", 2)
                    if tag in active or tag in done or tag in failed or not deps <= done or count > len(free):
                        continue
                    lock = take_lock(q / "locks" / tag)
                    if lock is None:
                        continue
                    if (q / "done" / tag).exists() or (q / "failed" / tag).exists():
                        lock.close()
                        continue
                    devices = free[:count]
                    attempt = len(names(q / "errors" / tag)) + 1
                    logfile = q / "logs" / f"{tag}.{job}.{uuid.uuid4().hex}.log"
                    with logfile.open("xb") as output:
                        proc = subprocess.Popen(row["argv"], env={**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(devices)},
                                                stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
                                                pass_fds=(lock.fileno(),))
                    active[tag] = (proc, lock, devices, row, attempt)
                    free = free[count:]
                    if not free or stopping:
                        break
            if completed or time.monotonic() - last_heartbeat >= 45 or not active:
                write_json(q / "workers" / f"{job}.json", dict(job=job, host=socket.gethostname(), time=time.time(),
                    active=[dict(id=a[3]["id"], pid=a[0].pid, gpus=a[2]) for a in active.values()]))
                state = progress(run, rows)
                # An allocation may have exited while every remaining task was locked.
                # When a newly published checkpoint opens a wider batch, fill that slot.
                profile = q / "submit_profile.json"
                if completed and state and state["ready_or_active"] > len(active) and profile.exists():
                    configured = json.loads(profile.read_text())
                    if len(state["workers"]) < configured["jobs"]:
                        try:
                            submit(argparse.Namespace(run=run, **configured), save_profile=False)
                        except (OSError, subprocess.SubprocessError) as error:
                            warnings.warn(f"Could not replenish idle Slurm slot: {error}")
                last_heartbeat = time.monotonic()
            if not active:
                if len(names(q / "done")) == len(rows) and (run / "DESIGN_FREEZE.json").exists():
                    from .campaign import submit_delivery
                    submit_delivery(run)
                return 1 if names(q / "failed") else 0
            time.sleep(2)
    finally:
        for proc, *_ in active.values():
            if proc.poll() is None:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        deadline = time.monotonic() + 20
        for proc, lock, *_ in active.values():
            try:
                proc.wait(timeout=max(0, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait()
            lock.close()
        write_json(q / "workers" / f"{job}.json", dict(job=job, host=socket.gethostname(), time=time.time(), active=[]))
    if signal.SIGUSR1 in stopping:
        subprocess.run(["scontrol", "requeue", job], check=True)
    return 0 if signal.SIGUSR1 in stopping else 1


def submit(args, *, save_profile=True):
    run = args.run.resolve()
    validate(json.loads((run / "queue/plan.json").read_text()))
    q = run / "queue"
    (q / "logs").mkdir(exist_ok=True)
    prefix = "lhan-srrm-" + key(str(run))[:10]
    with take_lock(q / "submit.lock", blocking=True):
        if save_profile:
            write_json(q / "submit_profile.json", {k: getattr(args, k) for k in
                       ("account", "partition", "qos", "gres", "jobs", "cpus", "mem", "time")})
        existing = subprocess.check_output(["squeue", "--me", "-h", "-o", "%j|%A"], text=True)
        known = dict(line.split("|", 1) for line in existing.splitlines() if "|" in line)
        for i in range(args.jobs):
            name = f"{prefix}-{i}"
            if name in known:
                print(f"{name} already queued {known[name]}", flush=True)
                continue
            script = Path(__file__).resolve().parents[1] / "slurm/drain.sh"
            cmd = ["sbatch", "--parsable", "--job-name", name, "--nodes=1", "--ntasks=1",
                   "--gres", args.gres, "--qos", args.qos, "--partition", args.partition,
                   "--cpus-per-task", str(args.cpus), "--mem", args.mem, "--time", args.time,
                   "--signal=B:USR1@120", "--requeue", "--output", str(q / "logs/slurm-%j.log"),
                   "--chdir", os.getcwd()]
            if args.account:
                cmd.extend(["--account", args.account])
            record = subprocess.check_output([*cmd, str(script), sys.executable, str(run)], text=True).strip()
            write_json(q / "submissions" / (record.split(";")[0] + ".json"),
                       dict(job=record, name=name, time=time.time(), sbatch=cmd))
            print(f"{name} submitted {record}", flush=True)


def status(run):
    q = run / "queue"
    rows = json.loads((q / "plan.json").read_text())
    done, failed = names(q / "done"), names(q / "failed")
    ready = [r["id"] for r in rows if key(r["id"]) not in done | failed and all(key(d) in done for d in r["deps"])]
    print(json.dumps(dict(tasks=len(rows), done=len(done), failed=len(failed), ready_or_active=len(ready),
                          failed_ids=[r["id"] for r in rows if key(r["id"]) in failed]), indent=2))


def main():
    cli = argparse.ArgumentParser()
    commands = cli.add_subparsers(dest="action", required=True)
    for action in ("drain", "submit", "status"):
        p = commands.add_parser(action)
        p.add_argument("--run", required=True, type=Path)
        if action == "submit":
            p.add_argument("--jobs", type=int, choices=(2, 3), default=2)
            for name in ("qos", "partition", "gres", "mem", "time"):
                p.add_argument("--" + name, required=True)
            p.add_argument("--cpus", type=int, required=True)
            p.add_argument("--account")
    args = cli.parse_args()
    if args.action == "submit":
        if not args.gres.startswith("gpu:") or args.gres.split(":")[-1] != "2":
            cli.error("--gres requires a two-GPU profile, e.g. gpu:2")
        submit(args)
    elif args.action == "status":
        status(args.run)
    else:
        if (args.run / "phase8/REQUEST.json").exists():
            from .campaign import speed_runtime
            return speed_runtime().phase8_worker(args.run.resolve())
        return drain(args.run)


if __name__ == "__main__":
    sys.exit(main())
