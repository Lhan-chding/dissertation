"""Verify the registered probe scorer on another Blackwell Pro 6000 SKU."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from sr_rule_mechanism.runtime.queue import take_lock, write_json


HERE = Path(__file__).resolve().parent
SKUS = {"RTX PRO 6000 Blackwell Server Edition", "RTX PRO 6000 Blackwell Max-Q Workstation Edition"}
BOUNDS = dict(token_max_abs=1e-3, sequence_sum_max_abs=1e-2, derived_metric_max_abs=1e-2)
REQUEST = "PROBE_PROFILE_REQUEST.json"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked(path, expected):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"Probe profile input changed: {path}")
    return json.loads(raw)


def request_for(run):
    pin = json.loads((run/"speed/ACTIVATION.json").read_bytes())
    design = sha(run/"DESIGN_FREEZE.json")
    if pin["design_sha256"] != design:
        raise ValueError("Profile enrollment belongs to another design")
    selected = pin["features"]["probe"]
    primary = checked(Path(selected["receipt"]), selected["sha256"])
    frozen = json.loads((run/"DESIGN_FREEZE.json").read_bytes())
    source, benchmark = sha(HERE/"probe.py"), sha(HERE/"probe_benchmark.py")
    if (primary["status"] != "PASS" or not primary["eligible"] or primary["profile"] != "cached"
            or primary["design_sha256"] != design or primary["source_sha256"] != source
            or primary["benchmark_sha256"] != benchmark
            or primary["baseline_sha256"] != frozen["sources"]["runtime/backend.py"]):
        raise ValueError("Missing a matching primary probe benchmark")
    return dict(design_sha256=design, primary=selected, source_sha256=source,
                probe_profile_sha256=sha(Path(__file__)), benchmark_sha256=benchmark)


def arm(run):
    write_json(run/"speed"/REQUEST, request_for(run))


def device():
    import torch
    import transformers
    if torch.cuda.device_count() != 1:
        return None
    return dict(name=torch.cuda.get_device_name(0), capability=list(torch.cuda.get_device_capability(0)),
                total_memory=torch.cuda.get_device_properties(0).total_memory, torch=str(torch.__version__),
                cuda=torch.version.cuda, transformers=str(transformers.__version__))


def eligible(primary, target):
    original = primary["hardware"]["gpu_names"]
    if not target or target["capability"] != [12, 0] or len(original) != 1:
        return False
    return (primary["torch_version"] == target["torch"] and original[0] != target["name"]
            and {n.removeprefix("NVIDIA ") for n in [original[0],target["name"]]} == SKUS)


def passed(result, primary, target):
    return (result.get("status") == "PASS" and result.get("profile") == "cached"
            and result.get("eligible") is True and result.get("repeats") == 1
            and result.get("hardware",{}).get("gpu_names") == [target["name"]]
            and result.get("torch_version") == target["torch"]
            and all(result.get(k) == primary[k] for k in
                    ("source_sha256","design_sha256","benchmark_sha256","baseline_sha256","policy_sha256"))
            and {p["family_set"] for p in result["panels"]} == {"small","wide","serialization"}
            and math.isfinite(result["speedup"]) and result["speedup"] >= 1.05
            and all(0 <= result[k] <= limit for k,limit in BOUNDS.items()))


def _maybe_profile(run):
    """One nonblocking claimant per design, implementation and exact device profile."""
    devices = os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    job = os.environ.get("SLURM_JOB_ID","")
    if not job.isdecimal() or len(devices) != 1 or not devices[0]:
        return
    path = run/"speed"/REQUEST
    try:
        request = json.loads(path.read_bytes())
    except FileNotFoundError:
        return
    if request != request_for(run):
        # Stale enrollment never authorizes a different scientific run or scorer.
        return
    primary = checked(Path(request["primary"]["receipt"]),request["primary"]["sha256"])
    target = device()
    if not eligible(primary,target):
        return
    key = hashlib.sha256(json.dumps([request,target],sort_keys=True).encode()).hexdigest()
    folder = run/"speed/probe_profiles"/key
    lock = take_lock(folder/"claim.lock")
    if lock is None:
        return
    with lock:
        marker = folder/"RESULT.json"
        if not marker.exists():
            end = os.environ.get("SLURM_JOB_END_TIME")
            if end and int(end)-time.time()<600:
                return
            dest = folder/f"attempt-{job}-{time.time_ns()}"
            dest.mkdir()
            out = dest/"benchmark.json"
            freeze = json.loads((run/"DESIGN_FREEZE.json").read_bytes())
            cmd = [sys.executable,"-m","sr_rule_speed.probe_benchmark","--run",str(run),
                   "--bundle",freeze["bundle"],"--bindings",str(run/"resolved_bindings.json"),
                   "--parent","b0","--repeats","1","--out",str(out)]
            with (dest/"benchmark.log").open("wb") as log:
                code = subprocess.run(cmd,cwd=run.parent,stdout=log,stderr=subprocess.STDOUT).returncode
            try:
                result = json.loads(out.read_bytes()) if out.is_file() else {}
                ok = code == 0 and passed(result,primary,target)
            except (ValueError, KeyError, TypeError):
                result, ok = {}, False
            write_json(marker,dict(status="PASS" if ok else "FALLBACK",job=job,device=target,request=request,
                                   receipt=str(out),sha256=sha(out) if out.is_file() else None,returncode=code,
                                   speedup=result.get("speedup"),errors={k:result.get(k) for k in BOUNDS}))
        entry = json.loads(marker.read_bytes())
        if entry["device"] != target or entry["request"] != request:
            raise ValueError("Wrong probe profile cache entry")
        if entry["status"] != "PASS":
            return
        result = checked(Path(entry["receipt"]),entry["sha256"])
        if not passed(result,primary,target):
            raise ValueError("Secondary probe receipt lost its binding")
        return dict(primary_sha256=request["primary"]["sha256"],receipt_sha256=entry["sha256"],
                    device=target["name"])


def maybe_profile(run):
    try:
        return _maybe_profile(run)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        # A sidecar failure only withholds this hardware-specific optimization.
        # No scientific token generation or optimizer update occurs here.
        print(json.dumps(dict(event="PROBE_PROFILE_UNAVAILABLE",error=str(error))),flush=True)
        return None


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("arm",))
    cli.add_argument("--run",type=Path,required=True)
    arm(cli.parse_args().run.resolve())
