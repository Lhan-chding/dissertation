"""Host-local DAG for the three sealed training repeats. No network or remote executor."""

import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

ROOT = Path("m50repeat")
STATE = ROOT / "queue"
MAX_GPU = 5
TRAIN = "sr_rule_multisource.m50_repeat"
REPORT = TRAIN + "_report"


@dataclass(frozen=True)
class Job:
    name: str
    needs: tuple
    cards: int
    args: tuple
    outputs: tuple


def jobs(full=False):
    reps = ("1", "2", "3")
    worker = "sr_rule_multisource.m50_full" if full else TRAIN
    report = worker + "_report"
    if not full:
        yield Job("seal", (), 0, (TRAIN, "seal"), tuple(f"r{n}/fork.json" for n in reps))
    for n in reps:
        ev = []
        for arm in ("ONE", "BI"):
            name = f"r{n}-{arm}"
            args = ("--rep", n, "--arm", arm)
            yield Job(
                name,
                () if full else ("seal",),
                2,
                (worker, "train", *args),
                (f"r{n}/{arm}/RESTORED.json",),
            )
        for i in range(4):
            for arm in ("ONE", "BI"):
                name = f"r{n}-{arm}"
                ev.append(f"{name}-dev-{i}")
                yield Job(
                    ev[-1],
                    (name,),
                    1,
                    (worker, "eval", "--rep", n, "--arm", arm, "--shard", str(i)),
                    (f"r{n}/eval/{arm}-{i}.json",),
                )
        yield Job(
            f"r{n}-report",
            tuple(ev),
            0,
            (report, "--rep", n),
            (f"r{n}/results.json", f"r{n}/training.json"),
        )
    yield Job("summary", tuple(f"r{n}-report" for n in reps), 0, (report,), ("summary.json",))


def stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def save(name, **info):
    tmp = STATE / f".{name}.tmp"
    tmp.write_text(json.dumps(dict(time=stamp(), **info), sort_keys=True) + "\n")
    tmp.replace(STATE / f"{name}.json")


def query(option, fields):
    args = ["nvidia-smi", f"--query-{option}={fields}", "--format=csv,noheader,nounits"]
    return [
        list(map(str.strip, s.split(",")))
        for s in subprocess.check_output(args, text=True, timeout=20).splitlines()
        if s.strip()
    ]


def idle(reserved):
    gpus = query("gpu", "index,name,memory.used,uuid")
    busy = set()
    own = set(reserved)
    indexes = {u: i for i, _, _, u in gpus}
    for uid, pid in query("compute-apps", "gpu_uuid,pid"):
        busy.add(uid)
        if uid in indexes and pid.isdecimal():
            try:
                if Path("/proc", pid).stat().st_uid == os.getuid():
                    own.add(indexes[uid])
            except FileNotFoundError:
                pass
    free = [
        i
        for i, name, used, u in gpus
        if name == "NVIDIA A100-SXM4-80GB" and u not in busy and i not in own and int(used) <= 8
    ]
    return free[: max(0, MAX_GPU - len(own))]


def eligible(job, done, running, failed):
    return (
        job.name not in done
        and job.name not in running
        and job.name not in failed
        and set(job.needs) <= done
    )


def admission_failure(job):
    """Only retry explicit GPU preflight failures with no work in this lane."""
    if not job.cards or any((ROOT / p).exists() for p in job.outputs):
        return False
    log = STATE / f"{job.name}.log"
    if not log.is_file():
        return False
    end = log.read_text(errors="replace").rstrip().splitlines()[-1:]
    rep, arm = job.name.split("-")[:2]
    if job.cards == 2:
        return end == ["ValueError: GPU is no longer free"] and not any(
            (ROOT / rep / arm).glob("*")
        )
    if end not in (["ValueError: Expected idle A100"], ["ValueError: Need idle A100"]):
        return False
    shard = int(job.args[-1])
    folder = ROOT / rep / "eval"
    return not (folder / "workers" / f"{arm}-{shard}").exists() and not any(
        (folder / "raw" / arm / f"{i:03d}").exists() for i in range(shard, 192, 4)
    )


def archive(files):
    dest = Path(tempfile.mkdtemp(prefix="incident-", dir=STATE))
    for path in files:
        if path.is_file():
            path.rename(dest / path.name)
    print(stamp(), "retained prior attempt", dest)


def attempts(job):
    return [STATE / (job.name + suffix) for suffix in (".started.json", ".failed.json", ".log")]


def resume_plan(plan):
    if not (STATE / "FAILED.json").is_file():
        raise RuntimeError("No terminated campaign to recover")
    saved = json.loads((STATE / "plan.json").read_text())
    if saved["max_gpu"] != MAX_GPU or saved["jobs"] != json.loads(
        json.dumps([vars(j) for j in plan])
    ):
        raise RuntimeError("Changed job plan")
    done = set()
    files = []
    for job in plan:
        ok = STATE / f"{job.name}.ok.json"
        if ok.exists():
            receipt = json.loads(ok.read_text())
            if (
                receipt["rc"] != 0
                or receipt["outputs"] != list(job.outputs)
                or not set(job.needs) <= done
                or not all((ROOT / x).is_file() for x in job.outputs)
            ):
                raise RuntimeError(f"Inconsistent receipt for {job.name}")
            done.add(job.name)
        elif any(f.exists() for f in attempts(job)):
            if not attempts(job)[1].is_file() or not admission_failure(job):
                raise RuntimeError(f"Inspect incomplete work for {job.name}")
            files.extend(attempts(job))
    archive(files + [STATE / f"{name}.json" for name in ("FAILED", "status", "supervisor", "plan")])
    return done


def await_shared():
    for i in range(4):
        pid = int((ROOT / f"shared-{i}.pid").read_text())
        expected = [ROOT / f"r{n}/shared/shard-{i}.json" for n in (1, 2, 3)]
        while not all(f.is_file() for f in expected):
            proc = Path("/proc", str(pid), "cmdline")
            if not proc.exists() or TRAIN.encode() not in proc.read_bytes():
                raise RuntimeError(f"Missing receipt for shared worker {i}")
            time.sleep(5)
    save("shared", shards=12)
    print(stamp(), "shared inputs complete")


def start(job, cards):
    if (
        any((ROOT / p).exists() for p in job.outputs)
        or (STATE / f"{job.name}.started.json").exists()
    ):
        raise RuntimeError(f"Already attempted {job.name}, inspect before recovery")
    cmd = [sys.executable, "-P", "-B", "-u", "-m", *job.args]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(cards))
    with (STATE / f"{job.name}.log").open("xb") as log:
        p = subprocess.Popen(
            cmd, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT
        )
    save(job.name + ".started", pid=p.pid, cards=cards, args=job.args)
    print(stamp(), "start", job.name, cards, p.pid)
    return p, cards


def await_four(base=Path("m50repeat")):
    """Do not compete with the live four-step supervisor for the same devices."""
    q = base / "queue"
    while not (q / "COMPLETE.json").is_file():
        if (q / "FAILED.json").exists():
            raise RuntimeError("Inspect four-step campaign failure before continuation")
        parent = json.loads((q / "status.json").read_text())
        save("status", pid=os.getpid(), phase="waiting_for_step4", parent=parent)
        if not Path("/proc", str(parent["pid"])).exists() and not (q / "COMPLETE.json").exists():
            raise RuntimeError("Four-step supervisor missing")
        time.sleep(15)
    for n in (1, 2, 3):
        for arm in ("ONE", "BI"):
            if not (base / f"r{n}" / arm / "RESTORED.json").is_file():
                raise RuntimeError("Missing restored parent")
    save("parents", complete=6)
    print(stamp(), "four-step campaign complete")


def supervise(full=False, completed=()):
    plan = list(jobs(full))
    save("plan", jobs=[vars(j) for j in plan], max_gpu=MAX_GPU)
    if full:
        await_four()
    else:
        await_shared()
    done, running, failed = set(completed), {}, {}
    previous = set()
    errors = 0
    while True:
        for j in plan:
            if j.name not in running:
                continue
            p, cards = running[j.name]
            rc = p.poll()
            if rc is None:
                continue
            del running[j.name]
            missing = [x for x in j.outputs if not (ROOT / x).is_file()]
            if rc == 0 and not missing:
                done.add(j.name)
                save(j.name + ".ok", pid=p.pid, rc=rc, outputs=j.outputs)
            else:
                failed[j.name] = dict(rc=rc, missing=missing)
                save(j.name + ".failed", pid=p.pid, rc=rc, missing=missing)
                if rc == 1 and admission_failure(j):
                    archive(attempts(j))
                    del failed[j.name]
                    previous.clear()
            print(stamp(), "finish", j.name, rc, missing)
        ready = [j for j in plan if eligible(j, done, running, failed)]
        if not running and not ready:
            if failed or "summary" not in done:
                raise RuntimeError(f"Incomplete DAG {failed}")
            save("COMPLETE", jobs=len(done), result=json.loads((ROOT / "summary.json").read_text()))
            print(stamp(), "COMPLETE", len(done))
            return
        reserved = {card for _, cards in running.values() for card in cards}
        free = []
        if any(j.cards and j.cards + len(reserved) <= MAX_GPU for j in ready):
            try:
                available = idle(reserved)
                free = [c for c in available if c in previous]
                previous = set(available)
                errors = 0
            except (OSError, ValueError, subprocess.SubprocessError) as e:
                previous = set()
                errors += 1
                print(stamp(), "GPU query failed, holding new launches", e)
                if errors >= 60:
                    raise
        else:
            previous = set()
        for j in ready:
            if j.cards > len(free):
                continue
            cards, free = free[: j.cards], free[j.cards :]
            running[j.name] = start(j, cards)
            previous.difference_update(cards)
        save(
            "status",
            pid=os.getpid(),
            done=sorted(done),
            failed=failed,
            running={k: dict(pid=p.pid, cards=c) for k, (p, c) in running.items()},
            waiting=[j.name for j in ready if j.name not in running],
        )
        time.sleep(8)


def main(full=False, resume=False):
    global ROOT, STATE
    if full:
        ROOT = Path("m50full")
        STATE = ROOT / "queue"
        if not (ROOT / "plan.json").is_file():
            raise RuntimeError("Missing frozen 24-step inputs")
    os.umask(0o077)
    STATE.mkdir(exist_ok=True)
    with (STATE / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (STATE / "COMPLETE.json").exists() or (
            not resume and (STATE / "supervisor.json").exists()
        ):
            raise RuntimeError("Existing campaign, check receipts")
        completed = resume_plan(list(jobs(full))) if resume else set()
        save("supervisor", pid=os.getpid(), sid=os.getsid(0), root=str(Path.cwd()))
        try:
            supervise(full, completed)
        except BaseException:
            save("FAILED", error=traceback.format_exc())
            raise


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["--full"], ["--resume"], ["--full", "--resume"]):
        raise SystemExit("Usage: m50_queue [--full] [--resume]")
    main(full="--full" in sys.argv, resume="--resume" in sys.argv)
