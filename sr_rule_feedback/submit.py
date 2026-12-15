"""Replenish only the fixed SRRF slots, including after a phase transition."""

import fcntl
import os
import subprocess
import sys
import time

from .common import RUN, read, require, save
from .registry import Q

PREFIX = "lhan-srrf-gpu-"
QOS = "soujanya-poria-startfund-2026-03"
# Repeated non-finite gradient failures in both SR-RULE runs on this node.
# Restrict only this campaign's two-GPU allocations that run backward passes.
EXCLUDE_BACKWARD = "gpu-pro6000-11"


def submit(full=False):
    require(
        (RUN / "DESIGN_FREEZE.json").exists() and RUN.parent == RUN.cwd(), "Wrong campaign root"
    )
    with (Q / "submission.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        listing = subprocess.check_output(
            ["squeue", "--me", "-h", "-o", "%j|%Z|%b|%q|%A"], text=True
        )
        slots = {}
        for line in listing.splitlines():
            name, directory, gpu, qos, jobid = line.split("|")
            if directory != str(RUN.parent) and not name.startswith(PREFIX):
                continue
            if gpu in ("N/A", "(null)", "") and not name.startswith(PREFIX):
                continue
            lane = int(name.removeprefix(PREFIX))
            require(
                directory == str(RUN.parent)
                and lane in range(4)
                and lane not in slots
                and qos == QOS
                and gpu == f"gres/gpu:pro6000:{1 if lane == 3 else 2}",
                f"Unexpected project job {jobid}",
            )
            slots[lane] = jobid
        plan = read(Q / "plan.json")
        done = {f.stem for f in (Q / "done").glob("*.json")}
        if full:
            require(
                all(k in done for k, j in plan.items() if j["op"] == "replay"), "Replays pending"
            )
        for lane in range(4 if full else 3):
            if lane in slots:
                continue
            n = 1 if lane == 3 else 2
            cmd = [
                "sbatch",
                "--parsable",
                "--partition=cluster02",
                "--account=rose",
                "--qos=" + QOS,
                "--job-name=" + PREFIX + str(lane),
                "--nodes=1",
                "--ntasks=1",
                *([f"--exclude={EXCLUDE_BACKWARD}"] if n == 2 else []),
                f"--gres=gpu:pro6000:{n}",
                f"--cpus-per-task={4 * n}",
                f"--mem={33 * n}G",
                "--signal=B:USR1@180",
                "--requeue",
                "--time=72:00:00",
                "--chdir=" + str(RUN.parent),
                "--output=" + str(RUN / "logs/%x-%j.log"),
                "sr_rule_feedback/launch.sh",
                "dispatch",
                "worker",
            ]
            clean = {
                k: v
                for k, v in os.environ.items()
                if not k.startswith("SLURM_") and k != "CUDA_VISIBLE_DEVICES"
            }
            result = subprocess.run(cmd, capture_output=True, text=True, env=clean)
            if result.returncode:
                print(result.stderr, flush=True)
                break
            job = result.stdout.strip().split(";")[0]
            require(job.isdecimal(), "Unknown submission response")
            slots[lane] = job
            save(
                Q / "submissions" / f"{job}.json",
                dict(job=job, time=time.time(), args=cmd),
                immutable=True,
            )
        print("SRRF slots", slots, flush=True)
        return slots


if __name__ == "__main__":
    submit("--full" in sys.argv)
