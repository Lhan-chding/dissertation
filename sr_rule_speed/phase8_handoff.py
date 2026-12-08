"""Move an allocated pair of GPUs from the broad queue to the approved phase."""

import argparse
import ctypes
import hashlib
import json
import os
import platform
from pathlib import Path
import select
import signal
import subprocess
import sys
import time


PROC = Path("/proc")
QUEUE = "sr_rule_mechanism.runtime.queue"


def kernel_call(number, *args):
    # The scientific Python build can lack pidfd bindings even on a newer kernel.
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError("No supported pidfd syscall ABI on this host")
    libc = ctypes.CDLL(None, use_errno=True)
    syscall = libc.syscall
    syscall.restype = ctypes.c_long
    result = syscall(ctypes.c_long(number), *args)
    if result < 0:
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))
    return result


def process_handle(pid):
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    return kernel_call(434, ctypes.c_int(pid), ctypes.c_uint(0))


def send(handle, sig):
    if hasattr(signal, "pidfd_send_signal"):
        signal.pidfd_send_signal(handle, sig)
    else:
        kernel_call(424, ctypes.c_int(handle), ctypes.c_int(sig), ctypes.c_void_p(), ctypes.c_uint(0))


def argv(pid):
    raw = (PROC / str(pid) / "cmdline").read_bytes().rstrip(b"\0")
    return tuple(os.fsdecode(value) for value in raw.split(b"\0")) if raw else ()


def status(pid):
    return dict(line.split(":", 1) for line in (PROC / str(pid) / "status").read_text().splitlines())


def is_batch(pid, job):
    env = (PROC / str(pid) / "environ").read_bytes().split(b"\0")
    if os.fsencode("SLURM_JOB_ID=" + job) not in env:
        return False
    components = (PROC / str(pid) / "cgroup").read_text().replace("\n", "/").split("/")
    return (b"SLURM_STEP_ID=batch" in env or b"SLURM_STEPID=batch" in env or
            ("job_" + job in components and "step_batch" in components))


def find_controller(run, job):
    tail = ("-m", QUEUE, "drain", "--run", str(run))
    candidates = []
    for folder in PROC.iterdir():
        if not folder.name.isdecimal():
            continue
        pid = int(folder.name)
        try:
            if folder.stat().st_uid == os.geteuid() and argv(pid)[1:] == tail and is_batch(pid, job):
                candidates.append(pid)
        except (PermissionError, ProcessLookupError, FileNotFoundError):
            continue
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one original batch worker for {job}, found {candidates}")
    return candidates[0]


def verified_children(parent, job, rows):
    verified = {}
    # Popen creates direct children in distinct sessions. The stopped parent cannot launch more.
    children = PROC / str(parent) / "task" / str(parent) / "children"
    for child in map(int, children.read_text().split()):
        info = status(child)
        if info["State"].strip().startswith("Z"):
            continue
        spec = rows.get(argv(child))
        if (spec is None or int(info["PPid"]) != parent or not is_batch(child, job)
                or os.getsid(child) != child):
            raise RuntimeError(f"Unrecognized child {child} of batch worker {parent}")
        task = spec["id"]
        from sr_rule_speed.phase8 import phase_entries
        if task in {row["id"] for row, _, _ in phase_entries(list(rows.values()))}:
            raise RuntimeError(f"Wait for the batch worker to release the selected task {task}")
        verified[child] = task
    return verified


def job_context(run):
    job = os.environ["SLURM_JOB_ID"]
    step = os.environ.get("SLURM_STEP_ID", os.environ.get("SLURM_STEPID", ""))
    if not job.isdecimal() or not step.isdecimal():
        raise RuntimeError("An overlapping numeric Slurm step is required")
    plan = (run / "queue/plan.json").read_bytes()
    freeze = json.loads((run / "DESIGN_FREEZE.json").read_text())
    if hashlib.sha256(plan).hexdigest() != freeze["queue_sha256"]:
        raise ValueError("Queue no longer matches the frozen plan")
    rows = {tuple(row["argv"]): row for row in json.loads(plan)}
    return job, rows


def transfer(run, inspect):
    job, rows = job_context(run)
    parent = find_controller(run, job)
    parent_fd = process_handle(parent)
    try:
        # Verify again with a stable process handle before any signal.
        if find_controller(run, job) != parent:
            raise RuntimeError("Batch worker identity changed")
        send(parent_fd, 0)
        children = verified_children(parent, job, rows)
        wait_channel = (PROC / str(parent) / "wchan").read_text().strip()
        print(json.dumps(dict(job=job, controller=parent, wait_channel=wait_channel,
                              registered_children=children)), flush=True)
        if inspect:
            return 0
        from sr_rule_speed.activation import check_phase8_request
        check_phase8_request(run)
        # Validate the two-card step before giving up any of the current work.
        cards = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if len(cards) != 2 or "" in cards or len(set(cards)) != 2:
            raise RuntimeError("The overlapping step must receive both GPUs")
        return switch(run, job, rows, parent, parent_fd)
    finally:
        os.close(parent_fd)


def switch(run, job, rows, parent, parent_fd):
    interrupted = []
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGUSR1):
        signal.signal(sig, lambda received, frame: interrupted.append(received))
    end = int(os.environ["SLURM_JOB_END_TIME"])
    if time.time() >= end - 150:
        raise RuntimeError("Allocation is already approaching its requeue boundary")
    old_signal = None
    proc = None
    try:
        # A sleeping dispatcher is between scheduling iterations. Its signal handler
        # will observe a pending termination at the loop guard when it is resumed.
        deadline = time.monotonic() + 15
        while "nanosleep" not in (PROC / str(parent) / "wchan").read_text():
            if interrupted or time.monotonic() > deadline:
                raise RuntimeError("Original controller did not reach its scheduling wait")
            time.sleep(.05)
        send(parent_fd, signal.SIGSTOP)
        deadline = time.monotonic() + 10
        while not status(parent)["State"].strip().startswith("T"):
            if time.monotonic() > deadline:
                raise RuntimeError("Could not pause original batch controller")
            time.sleep(.05)
        children = verified_children(parent, job, rows)
        if interrupted:
            raise InterruptedError("Step interrupted before transfer")
        poll = select.poll()
        handles = []
        try:
            for child in children:
                fd = process_handle(child)
                handles.append(fd)
                poll.register(fd, select.POLLIN)
            # After the first child is preempted, recover any transfer error by
            # requesting a Slurm restart under the durable phase selector.
            old_signal = signal.SIGUSR1
            for fd in handles:
                try:
                    send(fd, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            deadline = time.monotonic() + 30
            pending = set(handles)
            while pending:
                for fd, _ in poll.poll(250):
                    pending.discard(fd)
                    poll.unregister(fd)
                if pending and time.monotonic() > deadline:
                    raise RuntimeError("Original GPU children are still running")
        finally:
            for fd in handles:
                os.close(fd)
        cmd = [sys.executable, "-m", QUEUE, "drain", "--run", str(run)]
        proc = subprocess.Popen(cmd, start_new_session=True)
        old_signal = signal.SIGTERM
        while proc.poll() is None and not interrupted:
            info = status(parent)
            pending = int(info["ShdPnd"], 16) | int(info["SigPnd"], 16)
            if pending & (1 << (signal.SIGUSR1 - 1)) or time.time() >= end - 120:
                old_signal = signal.SIGUSR1
                break
            time.sleep(2)
        if signal.SIGUSR1 in interrupted:
            old_signal = signal.SIGUSR1
        if interrupted or old_signal == signal.SIGUSR1:
            return 1
        return proc.returncode
    finally:
        try:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=50)
        finally:
            if old_signal is not None:
                send(parent_fd, old_signal)
            send(parent_fd, signal.SIGCONT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--inspect", action="store_true")
    args = parser.parse_args()
    sys.exit(transfer(args.run.resolve(), args.inspect))
