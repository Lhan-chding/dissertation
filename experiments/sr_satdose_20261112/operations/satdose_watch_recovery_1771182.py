"""Monitor the single-lane 1771182 recovery, its CPU audit, and final MAIN pair.

With --execute, inspect once an hour until the final bundle verifies locally.
Use --once --execute for a single restartable check. CPU operations are submitted
to Slurm with durable, uniquely named attempts so loss of SSH cannot repeat a
generation, pairing, or audit. Run without arguments to print the offline plan.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path("/projects/_ssd/varunssd/louis-ssvc/sr_satdose_20261112/prepared_data_v1")
BASE = ROOT / "execution_releases/main_recovery_1771182_v1"
PAIR = ROOT / "execution_releases/parallel_main_v1/wave-06"
ORIGINAL = PAIR.parent / "RELEASE.json"
TRANSPORT = BASE / "watch_transport"
OPS = Path(__file__).resolve().parent
LOCAL = OPS.parents[2] / "artifacts/sr_satdose_20261112/parallel_main/recovery_1771182/watch"
PYTHON = "/projects/_ssd/varunssd/louis-ssvc/envs/ssvc-py312/bin/python"
QOS = "soujanya-poria-startfund-2026-03"
RECOVERY_NAME = "LH-SATDOSE-MAIN-11032-T1-s16-R1"
AUDITOR = "satdose_audit_main_recovery_1771182.py"
LAUNCHER = "final_operator/satdose_final_pair_after_recovery.py"
SHELL = "final_operator/run_final_pair_after_recovery.sh"
SELF = "satdose_watch_recovery_1771182.py"
SOURCE_PINS = {
    AUDITOR: "6cc56b1d0fd543e9732da9ebc13282464fd5e31f784abac1308a8a9045673ab0",
    LAUNCHER: "307c68745adf977d4453c16996f9e561ede864ed4f9a7aeade8005c47a21bcf3",
    SHELL: "f0c47a97a8cdb4ab7af1b1a5c45fb2c7e019ecaa732c1c7782c8ebb9d02ba999",
}
ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "RESIZING", "SIGNALING"}
MARK = "SATDOSE_RECOVERY_WATCH="
MODE = {"endpoint": "--endpoint", "launch": "--launch", "final": "--final"}


class WaitForObservation(Exception):
    """Transient transport, accounting, or not-yet-visible observations."""


def need(ok, message):
    if not ok:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat()


def safe(path):
    need(
        path.resolve(strict=True) == path and path.is_file(), "Noncanonical evidence: " + str(path)
    )
    return path


def sha(path):
    h = hashlib.sha256()
    with safe(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(safe(path).read_bytes())


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def publish(path, value, *, replace=False):
    need(path.parent.resolve(strict=True) == path.parent, "Noncanonical publication directory")
    data = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    try:
        if replace:
            os.replace(tmp, path)
        else:
            os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)
    sync_dir(path.parent)


def ref(path):
    return {"path": str(path.relative_to(ROOT)), "sha256": sha(path)}


def fields(x):
    return [
        "--release-sha256",
        x["release_sha256"],
        "--incident-sha256",
        x["incident_sha256"],
        "--authorization-sha256",
        x["authorization_sha256"],
        "--recovery-job-id",
        str(x["job"]),
    ]


def bind(x):
    need(set(x["sources"]) == {SELF, *SOURCE_PINS}, "Unexpected source inventory")
    for name, digest in SOURCE_PINS.items():
        need(x["sources"][name] == digest, "Unapproved operator: " + name)
    for name, digest in x["sources"].items():
        need(sha(BASE / name) == digest, "Recovery operator changed: " + name)
    for path, key in [
        (ORIGINAL, "release_sha256"),
        (BASE / "INCIDENT.json", "incident_sha256"),
        (BASE / "AUTHORIZATION.json", "authorization_sha256"),
    ]:
        need(sha(path) == x[key], "Recovery input changed: " + str(path))
    release = read(BASE / "RELEASE.json")
    need(
        release["job_id"] == x["job"]
        and release["job_name"] == RECOVERY_NAME
        and release["admission"] == ref(BASE / "ADMISSION.json"),
        "Wrong recovery job or admission",
    )


def scheduler(*args):
    env = os.environ.copy()
    env.pop("SLURM_CLUSTERS", None)
    try:
        p = subprocess.run(args, capture_output=True, text=True, timeout=60, env=env)
    except subprocess.TimeoutExpired as exc:
        raise WaitForObservation("Slurm observation timed out: " + args[0]) from exc
    if p.returncode:
        raise WaitForObservation(args[0] + ": " + p.stderr[-500:])
    return [line.split("|") for line in p.stdout.splitlines() if line.strip()]


def accounting(job, name, gpus):
    jid = str(job)
    rows = scheduler(
        "sacct",
        "-X",
        "-j",
        jid,
        "-nP",
        "-o",
        "JobIDRaw,JobName%100,User%50,Account%60,QOS%80,Partition,State%45,ExitCode,ReqTRES%250",
    )
    if not rows:
        raise WaitForObservation("Awaiting Slurm accounting for " + jid)
    need(
        len(rows) == 1
        and len(rows[0]) == 9
        and rows[0][:6] == [jid, name, "varun024", "rose", QOS, "cluster02"],
        "Foreign Slurm identity for " + jid,
    )
    state, exit_code, resources = rows[0][6:]
    tres = dict(r.split("=", 1) for r in resources.split(","))
    need(
        int(tres.get("gres/gpu", "0")) == gpus and int(tres.get("gres/gpu:pro6000", "0")) == gpus,
        "Wrong GPU request for " + jid,
    )
    return {"job": job, "state": state, "exit": exit_code}


def finished(row):
    if row["state"] in ACTIVE:
        return False
    need((row["state"], row["exit"]) == ("COMPLETED", "0:0"), "Job requires review: " + str(row))
    return True


def matching_jobs(name):
    rows = scheduler(
        "sacct",
        "-X",
        "--user=varun024",
        "--starttime=2026-12-05",
        "--name=" + name,
        "-nP",
        "-o",
        "JobIDRaw,JobName%100",
    )
    rows += scheduler("squeue", "-h", "--user=varun024", "--name=" + name, "-o", "%i|%j")
    need(
        all(len(r) == 2 and r[0].isdigit() and r[1] == name for r in rows),
        "Ambiguous CPU job query",
    )
    ids = {int(r[0]) for r in rows}
    need(len(ids) <= 1, "Multiple CPU jobs named " + name)
    return ids


def verified_command(path, digest, args):
    verify = (
        "import hashlib,pathlib,sys; p=pathlib.Path(sys.argv[1]); "
        "assert p.resolve(strict=True)==p; s=p.read_bytes(); "
        "assert hashlib.sha256(s).hexdigest()==sys.argv[2]; sys.argv=[str(p),*sys.argv[3:]]; "
        "exec(compile(s,str(p),'exec'),{'__name__':'__main__','__file__':str(p)})"
    )
    return [PYTHON, "-I", "-B", "-c", verify, str(path), digest, *args]


def op(stage, x, audit_sha):
    if stage == "launch":
        return verified_command(
            BASE / LAUNCHER, x["sources"][LAUNCHER], ["--launch", "--audit-sha256", audit_sha]
        )
    return verified_command(BASE / AUDITOR, x["sources"][AUDITOR], [MODE[stage], *fields(x)])


def submit_cpu(d, stage, name, x, audit_sha):
    d.mkdir(mode=0o700)
    cmd = op(stage, x, audit_sha)
    publish(d / "INTENT.json", {"name": name, "command": cmd, "binding": x, "utc": utc()})
    # The Slurm script executes only pinned, deployment-local sources and operands.
    script = (
        "#!/bin/sh\nset -eu\nunset PYTHONPATH PYTHONHOME\n"
        "export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2\n"
        "exec " + shlex.join(cmd) + "\n"
    )
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("SBATCH_") and k not in ("CUDA_VISIBLE_DEVICES", "SLURM_CLUSTERS")
    }
    try:
        p = subprocess.run(
            [
                "sbatch",
                "--parsable",
                "--no-requeue",
                "--job-name=" + name,
                "--account=rose",
                "--partition=cluster02",
                "--qos=" + QOS,
                "--nodes=1",
                "--ntasks=1",
                "--cpus-per-task=2",
                "--mem=6G",
                "--time=06:00:00",
                "--chdir=" + str(d),
                "--output=" + str(d / "stdout-%j.log"),
                "--error=" + str(d / "stderr-%j.log"),
            ],
            input=script,
            capture_output=True,
            text=True,
            timeout=90,
            env=env,
        )
    except subprocess.TimeoutExpired as exc:
        raise WaitForObservation("CPU submission timed out; reconciling " + name) from exc
    publish(d / "SUBMIT.json", {"returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr})
    if not p.returncode:
        need(p.stdout.strip().isdigit(), "Unrecognized CPU submission acknowledgement")
        return {"status": "CPU_SUBMITTED", "phase": stage, "job": int(p.stdout.strip())}
    if "QOSMaxSubmitJobPerUserLimit" in p.stderr and "Batch job submission failed:" in p.stderr:
        return {"status": "WAIT_FOR_CPU_JOB_SLOT", "phase": stage}
    raise RuntimeError("CPU submission requires review: " + p.stderr[-300:])


def safe_capacity_deferral(stage, row, d):
    if stage != "launch" or row["state"] != "FAILED" or row["exit"] != "3:0" or PAIR.exists():
        return False
    output = read(d / ("stdout-" + str(row["job"]) + ".log"))
    deferred = output.get("deferred", {})
    return (
        deferred.get("status") == "CAPACITY_DEFERRED"
        and deferred.get("wave") == 6
        and type(deferred.get("submission_mutations")) is int
        and deferred["submission_mutations"] == 0
    )


def transient_cpu_error(stage, row, d):
    # Retry only read-only accounting failures of our own audited command.
    if row["state"] != "FAILED" or row["exit"] not in {"1:0", "2:0"}:
        return False
    if stage == "launch":
        if PAIR.exists():
            return False
        error = read(d / f"stdout-{row['job']}.log").get("error", "")
        return error in {
            "Scheduler query failed: sacct",
            "Scheduler query failed: squeue",
            "Scheduler query failed: scontrol",
        }
    log = safe(d / f"stderr-{row['job']}.log")
    with log.open("rb") as f:
        f.seek(max(0, log.stat().st_size - 1800))
        lines = f.read().decode(errors="replace").splitlines()
    if not lines:
        return False
    return (
        lines[-1] == "ValueError: Slurm accounting emitted a warning"
        or re.fullmatch(r"ValueError: Slurm accounting warning for [0-9]+", lines[-1]) is not None
        or re.fullmatch(
            r"subprocess\.(CalledProcessError|TimeoutExpired): Command '\['sacct',.*", lines[-1]
        )
        is not None
    )


def ensure_cpu(stage, x, audit_sha=""):
    # Intents are retained even if SSH drops before it can return an sbatch ID.
    attempts = sorted(TRANSPORT.glob(stage + "-[0-9][0-9][0-9][0-9]"))
    for i, d in enumerate(attempts, 1):
        need(
            d.resolve(strict=True) == d and d.name == f"{stage}-{i:04d}", "Unexpected attempt path"
        )
        name = f"LH-R1771182-{stage}-{i:04d}"
        intent = read(d / "INTENT.json")
        need(
            intent["binding"] == x
            and intent["name"] == name
            and intent["command"] == op(stage, x, audit_sha),
            "CPU attempt binding mismatch",
        )
        ids = matching_jobs(name)
        ack_path = d / "SUBMIT.json"
        ack = read(ack_path) if ack_path.exists() else {}
        if ack.get("returncode") == 0:
            need(ack["stdout"].strip().isdigit(), "Invalid recorded CPU job id")
            ids.add(int(ack["stdout"].strip()))
        need(len(ids) <= 1, "CPU acknowledgement contradicts Slurm")
        if not ids:
            error = ack.get("stderr", "")
            if (
                ack.get("returncode")
                and "QOSMaxSubmitJobPerUserLimit" in error
                and "Batch job submission failed:" in error
            ):
                continue
            raise WaitForObservation("Awaiting reconciliation of " + name)
        row = accounting(ids.pop(), name, 0)
        if safe_capacity_deferral(stage, row, d) or transient_cpu_error(stage, row, d):
            continue
        return {"status": "CPU_COMPLETE" if finished(row) else "CPU_ACTIVE", "phase": stage, **row}
    i = len(attempts) + 1
    name = f"LH-R1771182-{stage}-{i:04d}"
    need(not matching_jobs(name), "Unbound prior CPU job")
    return submit_cpu(TRANSPORT / f"{stage}-{i:04d}", stage, name, x, audit_sha)


def verified_output(path, x, final=False):
    v = read(path)
    common = {
        "release": ref(ORIGINAL),
        "incident": ref(BASE / "INCIDENT.json"),
        "authorization": ref(BASE / "AUTHORIZATION.json"),
        "auditor_sha256": SOURCE_PINS[AUDITOR],
        "original_job_id": 1771182,
        "recovery_job_id": x["job"],
    }
    if final:
        expected = dict(
            status="MAIN_ALL_13760_CAPTURES_VERIFIED_WITH_PRESERVED_INTERRUPTED_ATTEMPT",
            responses=13760,
            endpoints=14,
            jobs=15,
            waves=7,
            lanes={"11031": 6880, "11032": 6880},
        )
    else:
        expected = dict(
            schema="sr-satdose-main-recovery-audit-v1",
            status="MAIN_RECOVERY_ENDPOINT_INDEPENDENTLY_VERIFIED",
            key="11032/T1/16",
            responses=256,
            unknown=0,
            original_completed=86,
            new_completed=170,
            interrupted_original_attempts=1,
        )
    need(
        all(v.get(k) == value for k, value in {**common, **expected}.items()),
        "Audit receipt mismatch: " + path.name,
    )
    return v


def inspect_pair(x, audit_sha):
    cmd = verified_command(
        BASE / LAUNCHER, x["sources"][LAUNCHER], ["--inspect", "--audit-sha256", audit_sha]
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=180)
    except subprocess.TimeoutExpired as exc:
        raise WaitForObservation("Final pair inspection timed out") from exc
    if p.returncode:
        detail = (p.stdout + p.stderr)[-750:]
        if any(
            issue in detail.lower()
            for issue in ("scheduler query failed:", "connection refused", "socket timed out")
        ):
            raise WaitForObservation("Final pair Slurm accounting is unavailable")
        raise RuntimeError("Final pair inspection failed: " + detail)
    value = json.loads(p.stdout)
    need(
        value.get("status") == "WAVE_RELEASE_CONFIRMED", "Final pair is missing a verified release"
    )
    jobs = value["result"]["jobs"]
    need(
        set(jobs) == {"11031", "11032"}
        and all(type(j) is int and j > 0 for j in jobs.values())
        and len(set(jobs.values())) == 2,
        "Invalid final job pair",
    )
    return jobs


def current(x):
    bind(x)
    gpu = accounting(x["job"], RECOVERY_NAME, 2)
    if not finished(gpu):
        done = sum(1 for _ in (BASE / "run/endpoint").glob("*.COMPLETE.json"))
        need(done <= 170, "Too many completed recovery records")
        return {
            "status": "RECOVERY_ACTIVE",
            **gpu,
            "retained_complete": 86,
            "recovery_complete_files": done,
            "recovery_assigned": 170,
        }
    status = ensure_cpu("endpoint", x)
    if status["status"] != "CPU_COMPLETE":
        return status
    audit = BASE / "INDEPENDENT_AUDIT.json"
    verified_output(audit, x)
    audit_sha = sha(audit)
    if not (PAIR / "RELEASE_RESULT.json").is_file():
        status = ensure_cpu("launch", x, audit_sha)
        if status["status"] != "CPU_COMPLETE":
            return status
    jobs = inspect_pair(x, audit_sha)
    pair = {
        seed: accounting(job, f"LH-SATDOSE-MAIN-{seed}-T1-s24", 2) for seed, job in jobs.items()
    }
    complete = [finished(row) for row in pair.values()]
    if not all(complete):
        return {"status": "FINAL_PAIR_ACTIVE", "lanes": pair, "endpoint_audit_sha256": audit_sha}
    status = ensure_cpu("final", x)
    if status["status"] != "CPU_COMPLETE":
        return status
    final = BASE / "FINAL_RECEIPT.json"
    receipt = verified_output(final, x, final=True)
    bundle = BASE / "FINAL_BUNDLE.json.gz"
    need(
        receipt["bundle"]
        == {"path": bundle.name, "sha256": sha(bundle), "bytes": bundle.stat().st_size},
        "Published final bundle changed",
    )
    return {
        "status": "FINAL_READY_TO_DOWNLOAD",
        "jobs": jobs,
        "receipt_sha256": sha(final),
        "bundle": receipt["bundle"],
        "endpoint_audit_sha256": audit_sha,
    }


def remote_tick(x):
    need(BASE.resolve(strict=True) == BASE, "Invalid recovery directory")
    TRANSPORT.mkdir(mode=0o700, exist_ok=True)
    need(TRANSPORT.resolve(strict=True) == TRANSPORT, "Invalid transport directory")
    with (TRANSPORT / "coordinator.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            return current(x)
        except WaitForObservation as exc:
            return {"status": "WAIT_FOR_OBSERVATION", "error": str(exc)}


def ssh_command(argv):
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=3",
        "eee-cluster",
        shlex.join(argv),
    ]


def remote(x):
    cmd = verified_command(
        BASE / SELF, x["sources"][SELF], ["--remote-tick", json.dumps(x, separators=(",", ":"))]
    )
    p = subprocess.run(ssh_command(cmd), capture_output=True, text=True)
    if p.returncode == 255 or "too many connections" in (p.stderr + p.stdout).lower():
        raise WaitForObservation("SSH unavailable: " + (p.stderr or p.stdout)[-350:])
    need(p.returncode == 0, "Remote tick failed: " + p.stderr[-500:])
    rows = [s[len(MARK) :] for s in p.stdout.splitlines() if s.startswith(MARK)]
    need(len(rows) == 1, "Invalid remote tick response")
    return json.loads(rows[0])


def download(state, x, value):
    dest = state / "final"
    if not dest.is_dir():
        attempts = sorted(state.glob("download-*"))
        tmp = state / ("download-" + str(len(attempts) + 1).zfill(4))
        tmp.mkdir()
        for name, digest in [
            ("FINAL_RECEIPT.json", value["receipt_sha256"]),
            ("FINAL_BUNDLE.json.gz", value["bundle"]["sha256"]),
        ]:
            with (tmp / name).open("xb") as f:
                p = subprocess.run(
                    ssh_command(["cat", "--", str(BASE / name)]), stdout=f, stderr=subprocess.PIPE
                )
            if p.returncode or sha(tmp / name) != digest:
                raise WaitForObservation("Incomplete transfer retained at " + str(tmp / name))
        verify_local(tmp, x)
        tmp.rename(dest)
        sync_dir(state)
    else:
        need(
            sha(dest / "FINAL_RECEIPT.json") == value["receipt_sha256"]
            and sha(dest / "FINAL_BUNDLE.json.gz") == value["bundle"]["sha256"],
            "Local final evidence changed",
        )
        verify_local(dest, x)
    return dict(
        status="MAIN_RECOVERY_AND_FINAL_MERGE_VERIFIED", directory=str(dest), jobs=value["jobs"]
    )


def verify_local(directory, x):
    path = OPS / AUDITOR
    need(sha(path) == x["sources"][AUDITOR], "Local auditor changed")
    p = subprocess.run(
        [sys.executable, "-B", str(path), "--verify-directory", str(directory), *fields(x)],
        capture_output=True,
        text=True,
    )
    need(p.returncode == 0, "Downloaded final bundle did not verify: " + p.stderr[-500:])


def event_key(value):
    lanes = value.get("lanes", {})
    return (
        value.get("status"),
        value.get("phase"),
        value.get("job"),
        value.get("state"),
        tuple(sorted((seed, row.get("job"), row.get("state")) for seed, row in lanes.items())),
    )


def append_log(path, value):
    with path.open("a") as log:
        log.write(json.dumps(value, sort_keys=True) + "\n")
        log.flush()
        os.fsync(log.fileno())


def run_local(x, state, once):
    state = state.resolve()
    state.mkdir(parents=True, exist_ok=True)
    with (state / "supervisor.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        binding = state / "BINDING.json"
        if not binding.exists():
            publish(binding, x)
        need(read(binding) == x, "Local watcher binding changed")
        while True:
            try:
                value = remote(x)
                if value["status"] == "FINAL_READY_TO_DOWNLOAD":
                    value = download(state, x, value)
            except WaitForObservation as e:
                value = dict(status="WAIT_FOR_OBSERVATION", error=str(e))
            except Exception as e:
                value = dict(status="NEEDS_REVIEW", error=str(e))
            value["utc"] = utc()
            latest = state / "LATEST.json"
            prior = read(latest) if latest.exists() else {}
            append_log(state / "OBSERVATIONS.jsonl", value)
            if event_key(value) != event_key(prior):
                append_log(state / "NOTIFICATIONS.jsonl", value)
            publish(latest, value, replace=True)
            print(json.dumps(value), flush=True)
            if value["status"] == "NEEDS_REVIEW":
                return 2
            if once or value["status"] == "MAIN_RECOVERY_AND_FINAL_MERGE_VERIFIED":
                return 0
            time.sleep(3600)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--state-dir", type=Path, default=LOCAL)
    parser.add_argument("--recovery-job-id", type=int)
    for key in ("release", "incident", "authorization"):
        parser.add_argument("--" + key + "-sha256")
    parser.add_argument("--remote-tick", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.remote_tick:
        print(MARK + json.dumps(remote_tick(json.loads(args.remote_tick))), flush=True)
        return 0
    if not args.execute:
        print(
            json.dumps(
                {
                    "scope": "11032/T1/16 recovery then T1/24 final pair and independent audit",
                    "interval_seconds": 3600,
                    "mode": "LOCAL_PLAN_ONLY",
                }
            )
        )
        return 0
    x = dict(
        job=args.recovery_job_id,
        release_sha256=args.release_sha256,
        incident_sha256=args.incident_sha256,
        authorization_sha256=args.authorization_sha256,
    )
    need(
        type(x["job"]) is int and x["job"] > 0 and x["job"] not in (1771181, 1771182),
        "Missing distinct recovery GPU ID",
    )
    need(
        all(re.fullmatch("[a-f0-9]{64}", x[k] or "") for k in x if k != "job"),
        "Explicit published release, incident and authorization hashes required",
    )
    x["sources"] = {
        SELF: sha(Path(__file__).resolve()),
        AUDITOR: sha(OPS / AUDITOR),
        SHELL: sha(OPS.parent / "scheduling" / Path(SHELL).name),
        LAUNCHER: sha(OPS / Path(LAUNCHER).name),
    }
    need(
        all(x["sources"][k] == v for k, v in SOURCE_PINS.items()),
        "Local deployment sources changed",
    )
    return run_local(x, args.state_dir, args.once)


if __name__ == "__main__":
    raise SystemExit(main())
