"""One-shot Slurm CPU check of the exact walltime requeue path."""

import os
import signal
import time

from .common import RUN, read, require, save
from .continuation import requeue


def main():
    job = os.environ["SLURM_JOB_ID"]
    require(
        job.isdecimal()
        and os.environ["SLURM_JOB_NAME"] == "lhan-srrf-resume-check"
        and not int(os.environ.get("SLURM_GPUS", "0")),
        "Expected the isolated CPU job",
    )
    root = RUN / "queue" / "resume_check" / job
    checkpoint = root / "cursor.json"
    if checkpoint.exists():
        first = read(checkpoint)
        require(
            first["job"] == job
            and first["next"] == 2
            and int(os.environ["SLURM_RESTART_COUNT"]) >= 1,
            "Expected Slurm restart at step two",
        )
        save(
            root / "PASS.json",
            dict(
                job=job,
                status="PASS",
                first=first,
                resumed_at=2,
                finished=time.time(),
                restarts=int(os.environ["SLURM_RESTART_COUNT"]),
            ),
            immutable=True,
        )
        print("RESUMED", job, "cursor=2")
        return
    require(not int(os.environ.get("SLURM_RESTART_COUNT", "0")), "No cursor on restart")
    save(checkpoint, dict(job=job, next=2, start=time.time()), immutable=True)
    received = []
    signal.signal(signal.SIGUSR1, lambda n, frame: received.append(n))
    signal.raise_signal(signal.SIGUSR1)
    if signal.SIGUSR1 in received:
        print("REQUEUE", job, "cursor=1", flush=True)
        requeue(job, "walltime")


if __name__ == "__main__":
    main()
