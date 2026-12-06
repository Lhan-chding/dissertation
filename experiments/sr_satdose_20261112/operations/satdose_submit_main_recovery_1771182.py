"""Prepare or launch the single 11032/T1/16 technical recovery on the cluster.

--prepare binds the staged inputs; --execute authenticates that binding, runs the
CPU preflight and submits the held GPU job. Repeating --execute reconciles an
accepted submission, including a disconnect before its release acknowledgement.
"""

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import subprocess
from contextlib import contextmanager
from pathlib import Path

ROOT = Path("/projects/_ssd/varunssd/louis-ssvc/sr_satdose_20261112/prepared_data_v1")
BASE = ROOT / "execution_releases/main_recovery_1771182_v1"
ORIGINAL = ROOT / "execution_releases/parallel_main_v1/RELEASE.json"
ORIGINAL_SHA = "6f9117817ab521bfa9ace0bc0bf8dfce1de0098865f7e1b051a84f75d11eed33"
INCIDENT_SHA = "8364269835bcdf2ce263cd46d1ab3c16373f0eef2050af4bea9721e7006c82d3"
OPERATOR = ROOT / "external_parallel_main_v1/operations/satdose_launch_parallel_main.py"
OPERATOR_SHA = "28d3e0785d834e35a3119d8af4f5e5d7fffdc70b1ad8e277b476cb0d0efd0989"
CONTROLLER = BASE / "satdose_recover_main_1771182.py"
SCRIPT = BASE / "run_main_recovery_1771182.sh"
JOB_NAME = "LH-SATDOSE-MAIN-11032-T1-s16-R1"
SELECTION = dict(start_seed=11032, arm="T1", step=16)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def original_operator():
    require(
        OPERATOR.resolve(strict=True) == OPERATOR
        and hashlib.sha256(OPERATOR.read_bytes()).hexdigest() == OPERATOR_SHA,
        "Original Slurm operator changed",
    )
    spec = importlib.util.spec_from_file_location("satdose_original_launcher", OPERATOR)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@contextmanager
def submission_lock():
    path = BASE / "SUBMISSION.lock"
    fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield
    finally:
        os.close(fd)


def admission(m):
    original = m.ref(ORIGINAL)
    require(original["sha256"] == ORIGINAL_SHA, "Original release digest differs")
    incident = m.ref(BASE / "INCIDENT.json")
    require(incident["sha256"] == INCIDENT_SHA, "Original incident evidence changed")
    interrupted = m.read(BASE / "INCIDENT.json")["interrupted_request_id"]
    auth = m.read(BASE / "AUTHORIZATION.json")
    require(
        auth.get("failed_job") == 1771182
        and auth.get("retry_interrupted_request") is True
        and auth.get("request_id") == interrupted,
        "Explicit interrupted-request replay decision missing",
    )
    return dict(
        schema="sr-satdose-main-recovery-1771182-v1",
        failed_job=1771182,
        selection=SELECTION,
        release=original,
        incident=incident,
        authorization=m.ref(BASE / "AUTHORIZATION.json"),
        controller=m.ref(CONTROLLER),
    )


def check_gpu_job(m, job):
    fields = m.fields_for(job)
    expected = dict(
        JobId=str(job),
        JobName=JOB_NAME,
        Partition="cluster02",
        QOS=m.QOS,
        Account="rose",
        Requeue="0",
        NumTasks="1",
        NumCPUs="8",
        TimeLimit="06:00:00",
        WorkDir=str(BASE),
        Command=str(SCRIPT),
        StdOut=str(BASE / f"recovery-{job}.out"),
        StdErr=str(BASE / f"recovery-{job}.err"),
    )
    require(
        all(fields.get(k) == v for k, v in expected.items())
        and fields["UserId"].startswith(m.USER + "("),
        "Unexpected recovery job identity",
    )
    tres = m.tres(fields["ReqTRES"])
    require(
        all(
            tres.get(k) == v
            for k, v in {
                "cpu": "8",
                "mem": "66G",
                "node": "1",
                "gres/gpu": "2",
                "gres/gpu:pro6000": "2",
            }.items()
        ),
        "Wrong recovery allocation",
    )
    return fields


def verified_job_ids(m):
    query = m.observed(
        [
            "sacct",
            "-X",
            "-nP",
            "-S",
            "2026-12-05",
            "-u",
            m.USER,
            "--name=" + JOB_NAME,
            "-o",
            "JobIDRaw,JobName%100",
        ]
    )
    queue = m.observed(["squeue", "-h", "-u", m.USER, "--name=" + JOB_NAME, "-o", "%i|%j"])
    rows = [line.split("|") for line in (query + "\n" + queue).splitlines() if line.strip()]
    require(
        all(len(row) == 2 and row[0].isdigit() and row[1] == JOB_NAME for row in rows),
        "Unexpected recovery scheduler observation",
    )
    return {int(row[0]) for row in rows}


def array_aware_capacity(m):
    """Count expanded array elements including unmaterialized pending elements."""
    qos_line = m.observed(
        [
            "sacctmgr",
            "-nP",
            "show",
            "qos",
            "where",
            "name=" + m.QOS,
            "format=Name%80,GrpTRES%256,MaxSubmitPU",
        ]
    ).strip()
    name, limits, submit_limit = qos_line.split("|")
    require(name == m.QOS and submit_limit.isdigit(), "Unknown teacher QoS limit")
    gpu_limit = int(m.tres(limits)["gres/gpu:pro6000"])
    queue = m.observed(["squeue", "-r", "-h", "--qos=" + name, "-o", "%i|%u|%T"])
    seen = set()
    slots = used = pending = held = 0
    for line in queue.splitlines():
        task, user, state = line.split("|")
        require(
            re.fullmatch(r"[1-9][0-9]*(?:_[0-9]+)?", task) and task not in seen,
            "Unknown or duplicate queue element",
        )
        seen.add(task)
        if "_" in task:
            parent, index = task.split("_")
            record = m.observed(["scontrol", "show", "job", "--oneliner", task])
            require(len(record.strip().splitlines()) == 1, "Expected one array element")
            fields = {}
            for key in (
                "ArrayJobId",
                "ArrayTaskId",
                "QOS",
                "UserId",
                "JobState",
                "Reason",
                "Priority",
                "ReqTRES",
                "AllocTRES",
            ):
                (value,) = re.findall(r"(?:^|\s)" + key + r"=(\S+)", record)
                fields[key] = value
            require(
                fields["ArrayJobId"] == parent and fields["ArrayTaskId"] == index,
                "Wrong array element",
            )
        else:
            fields = m.fields_for(task)
        require(
            fields["QOS"] == name
            and fields["UserId"].startswith(user + "(")
            and fields["JobState"] == state,
            "Queue changed during observation",
        )
        slots += int(user == m.USER)
        if state == "PENDING" and (fields["Reason"], fields["Priority"]) == ("JobHeldUser", "0"):
            held += 1
            continue
        require(
            state in {"RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED", "PENDING"},
            "Unknown allocation state",
        )
        res = m.tres(fields["ReqTRES" if state == "PENDING" else "AllocTRES"])
        typed = sum(int(v) for k, v in res.items() if k.startswith("gres/gpu:"))
        count = int(res.get("gres/gpu:pro6000", "0")) + max(
            0, int(res.get("gres/gpu", "0")) - typed
        )
        if state == "PENDING":
            pending += count
        else:
            used += count
    return dict(
        qos=name,
        gpu_limit=gpu_limit,
        running_gpu=used,
        runnable_gpu=pending,
        gpu_headroom=gpu_limit - used - pending,
        submitted_jobs=slots,
        held_jobs=held,
        submission_limit=int(submit_limit),
        free_slots=int(submit_limit) - slots,
        observed_at_utc=m.now(),
    )


def recovery_capacity(m):
    observed = m.capacity()
    if observed.get("detail") == "Unresolved or duplicate queue job":
        try:
            return array_aware_capacity(m)
        except (KeyError, OSError, ValueError) as exc:
            return dict(observed, detail=str(exc))
    return observed


def submit(m, aref):
    intent = BASE / "SUBMIT_INTENT.json"
    admitted = BASE / "RELEASE.json"
    published = BASE / "RELEASE_RESPONSE.json"
    command = [
        "sbatch",
        "--parsable",
        "--hold",
        "--account=rose",
        "--qos=" + m.QOS,
        "--job-name=" + JOB_NAME,
        "--partition=cluster02",
        "--nodes=1",
        "--ntasks=1",
        "--cpus-per-task=8",
        "--mem=66G",
        "--gpus=pro6000:2",
        "--time=06:00:00",
        "--no-requeue",
        "--export=ALL",
        "--chdir=" + str(BASE),
        "--output=" + str(BASE / "recovery-%j.out"),
        "--error=" + str(BASE / "recovery-%j.err"),
        str(SCRIPT),
        aref["sha256"],
    ]
    if published.exists():
        existing = m.read(admitted)
        require(
            existing["admission"] == aref and m.read(published)["returncode"] == 0,
            "Existing receipt differs from this submission",
        )
        return {"status": "RELEASED", "job_id": existing["job_id"]}
    if not intent.exists():
        require(not verified_job_ids(m), "Recovery job already exists without local intent")
        capacity = recovery_capacity(m)
        if capacity.get("free_slots", 0) < 1 or capacity.get("gpu_headroom", 0) < 2:
            return {"status": "WAIT_FOR_CAPACITY", "capacity": capacity}
        preflight = subprocess.run(
            [
                m.PYTHON,
                "-I",
                "-B",
                str(CONTROLLER),
                "--admission",
                str(BASE / "ADMISSION.json"),
                "--admission-sha256",
                aref["sha256"],
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        require(preflight.returncode == 0, "CPU preflight failed: " + preflight.stderr[-2000:])
        capacity = recovery_capacity(m)
        if capacity.get("free_slots", 0) < 1 or capacity.get("gpu_headroom", 0) < 2:
            return {"status": "WAIT_FOR_CAPACITY", "capacity": capacity}
        m.put(
            intent,
            dict(
                admission=aref,
                argv=command,
                launcher=m.ref(SCRIPT),
                preflight=preflight.stdout,
                observed_at_utc=m.now(),
                capacity=capacity,
            ),
        )
        response = m.run(command)
        m.put(BASE / "SUBMIT_RESPONSE.json", response)
        require(
            response["returncode"] == 0 and response["stdout"].strip().isdigit(),
            "Submission did not return an unambiguous job ID",
        )
        job = int(response["stdout"].strip())
    else:
        recorded = m.read(intent)
        require(
            recorded["admission"] == aref
            and recorded["argv"] == command
            and recorded["launcher"] == m.ref(SCRIPT),
            "Interrupted intent differs",
        )
        ids = verified_job_ids(m)
        require(len(ids) == 1, "Interrupted submission needs reconciliation; no new sbatch")
        job = ids.pop()
    fields = check_gpu_job(m, job)
    held = fields["JobState"] == "PENDING" and fields["Reason"] == "JobHeldUser"
    if not admitted.exists():
        require(held, "Unbound scheduler job already released")
        m.put(
            admitted,
            dict(
                job_id=job,
                job_name=JOB_NAME,
                admission=aref,
                resources=m.tres(fields["ReqTRES"]),
                launcher=m.ref(SCRIPT),
                submit_intent=m.ref(intent),
                timestamp=m.now(),
            ),
        )
    rec = m.read(admitted)
    require(rec["job_id"] == job and rec["admission"] == aref, "Foreign submission receipt")
    if held:
        release = m.run(["scontrol", "release", str(job)])
        require(release["returncode"] == 0, "Could not release confirmed recovery job")
    else:
        require(
            fields["JobState"] in {"PENDING", "RUNNING", "COMPLETING", "COMPLETED"}
            and fields["Reason"] != "JobHeldAdmin",
            "Inspect existing scheduler state",
        )
        release = dict(returncode=0, observation=fields, reconciled=True)
    m.put(published, release)
    return {"status": "RELEASED", "job_id": job}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true")
    group.add_argument("--execute", action="store_true")
    parser.add_argument("--admission-sha256")
    args = parser.parse_args()
    require(BASE.resolve(strict=True) == BASE, "Unexpected recovery directory")
    m = original_operator()
    doc = admission(m)
    p = BASE / "ADMISSION.json"
    with submission_lock():
        if args.prepare and not p.exists():
            m.put(p, doc)
        require(m.read(p) == doc, "Recovery admission changed")
        ref = m.ref(p)
        if args.prepare:
            result = {"status": "PREPARED", "admission": ref}
        else:
            require(
                re.fullmatch(r"[0-9a-f]{64}", args.admission_sha256 or "")
                and ref["sha256"] == args.admission_sha256,
                "Supply exact recovery admission SHA",
            )
            result = submit(m, ref)
    print(json.dumps(result, sort_keys=True), flush=True)
    return 3 if result["status"] == "WAIT_FOR_CAPACITY" else 0


if __name__ == "__main__":
    raise SystemExit(main())
