"""Import only exact historical evaluations on CPU before GPU workers are needed."""

import os
import socket
import time

from .common import read, require, save
from .dispatch import run_task
from .registry import OLD_ARMS, Q


def eligible(unit):
    if unit["op"] != "eval" or unit["deps"]:
        return False
    row = unit["row"]
    if row["panel"] == "DEV":
        return row["arm"] in OLD_ARMS and int(row["step"]) in (2, 8, 16)
    return row["panel"] == "E1_FREE" and row["task"] == "A" and row["arm"].endswith("_PRE")


def main():
    import fcntl

    require(
        os.environ.get("CUDA_VISIBLE_DEVICES", "") in ("", "-1", "NoDevFiles"), "CPU import only"
    )
    jobs = read(Q / "plan.json")
    selected = {k: j for k, j in jobs.items() if eligible(j)}
    require(len(selected) == 52, "Unexpected cache inventory")
    count = 0
    for name, unit in selected.items():
        start = time.time()
        dest = Q / "done" / f"{name}.json"
        with (Q / "locks" / name).open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if dest.exists():
                continue
            try:
                result = run_task(unit)
            except ValueError as exc:
                if str(exc) != "Free-generation worker requires one visible GPU":
                    raise
                print("GPU required", name, flush=True)
                continue
            require(result["n_generated"] == 0, "Unexpected CPU generation")
            save(
                dest,
                dict(
                    task=name,
                    start=start,
                    end=time.time(),
                    host=socket.gethostname(),
                    job=os.environ["SLURM_JOB_ID"],
                    result=result,
                ),
                immutable=True,
            )
            count += result["n_reused"]
            print("REUSED", name, count, flush=True)


if __name__ == "__main__":
    main()
