"""Admit exact singleton prefix sharing on a peer GPU after a fresh local comparison."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from . import eval_exact
from .eval_exact_benchmark import device_mode
from .probe_profile import HERE, checked, device, sha, take_lock, write_json

REQUEST = "EXACT_PROFILE_REQUEST.json"


def request_for(run):
    primary = json.loads((run/"speed/ACTIVATION.json").read_bytes())["features"]["eval"]
    path = Path(primary["receipt"])
    checked(path, primary["sha256"])
    exact = eval_exact.validate_receipt(path)
    speed = json.loads((run/"speed/BENCHMARK_STATUS.json").read_bytes())
    baseline = Path(speed["results"]["eval"]["receipt"])
    if (baseline.parent.parent != Path(speed["directory"]) or sha(baseline) != exact["prior_receipt_sha256"]
            or speed["results"]["eval"]["sha256"] != exact["prior_receipt_sha256"]
            or exact["design_sha256"] != sha(run/"DESIGN_FREEZE.json")
            or exact["benchmark_sha256"] != sha(HERE/"eval_exact_benchmark.py")):
        raise ValueError("First-stage singleton baselines or primary exact measurement changed")
    archives = {str(p):sha(p) for p in baseline.parent.glob("*-baseline.json")}
    if len(archives)!=4 or set(archives.values()) != {g["saved_baseline_sha256"] for g in exact["groups"]}:
        raise ValueError("Archived singleton RAW differs from the primary comparison")
    return dict(primary=primary, design_sha256=exact["design_sha256"], baseline_dir=str(baseline.parent),
                exact_profile_sha256=sha(Path(__file__)), archives=archives,
                sources={n:sha(HERE/n) for n in ("eval_exact.py","eval_exact_benchmark.py",
                                                "eval_batch.py","eval_benchmark.py","probe_profile.py")})


def arm(run):
    write_json(run/"speed"/REQUEST, request_for(run))


def accepted(path, primary, target):
    report = eval_exact.validate_receipt(path)
    checks = [check for group in report["groups"] for check in group["checks"]]
    return (all(report[k]==primary[k] for k in ("source_sha256","benchmark_sha256","dispatch_sha256",
            "design_sha256","bindings_sha256","prior_receipt_sha256","inputs_sha256","policy_sha256"))
            and report["device"]==target and report["device_comparison_mode"]=="fresh_blackwell_peer"
            and report["baseline_timing_scope"]=="fresh matched singleton" and report["formal_requests_written"]==0
            and len(checks)==8 and all(c["passed"] and c["bit_exact_logprobs"] for c in checks)
            and {g["saved_baseline_sha256"] for g in report["groups"]}==
                {g["saved_baseline_sha256"] for g in primary["groups"]})


def _maybe_profile(run):
    visible=os.environ.get("CUDA_VISIBLE_DEVICES","").split(",")
    job=os.environ.get("SLURM_JOB_ID","")
    if len(visible)!=1 or not visible[0] or not job.isdecimal():
        return
    request=json.loads((run/"speed"/REQUEST).read_bytes())
    primary=checked(Path(request["primary"]["receipt"]),request["primary"]["sha256"])
    target=device()
    if not target:
        return
    target={k:v for k,v in target.items() if k!="total_memory"}
    if device_mode(primary["device"],target,True)!="fresh_blackwell_peer" or request!=request_for(run):
        return
    key=hashlib.sha256(json.dumps([request,target],sort_keys=True).encode()).hexdigest()
    folder=run/"speed/exact_profiles"/key
    lock=take_lock(folder/"claim.lock")
    if lock is None:
        return
    with lock:
        marker=folder/"RESULT.json"
        if not marker.exists():
            end=os.environ.get("SLURM_JOB_END_TIME")
            if end and int(end)-time.time()<600:
                return
            out=run.parent/"speed_validation"/f"exact-profile-{job}-{time.time_ns()}"
            out.parent.mkdir(exist_ok=True)
            freeze=json.loads((run/"DESIGN_FREEZE.json").read_bytes())
            cmd=[sys.executable,"-m","sr_rule_speed.eval_exact_benchmark","--run",str(run),
                 "--bundle",freeze["bundle"],"--bindings",str(run/"resolved_bindings.json"),
                 "--baseline-dir",request["baseline_dir"],"--out",str(out),"--fresh-baseline"]
            with out.with_suffix(".log").open("wb") as log:
                rc=subprocess.run(cmd,cwd=run.parent,stdout=log,stderr=subprocess.STDOUT).returncode
            path=out/"result.json"
            try:
                ok=rc==0 and path.exists() and accepted(path,primary,target)
            except (KeyError,TypeError,ValueError):
                ok=False
            write_json(marker,dict(status="PASS" if ok else "FALLBACK",request=request,device=target,
                       job=job,returncode=rc,receipt=str(path),sha256=sha(path) if path.exists() else None))
        entry=json.loads(marker.read_bytes())
        if entry["status"]!="PASS" or entry["request"]!=request or entry["device"]!=target:
            return
        receipt=Path(entry["receipt"])
        if sha(receipt)!=entry["sha256"] or not accepted(receipt,primary,target):
            raise ValueError("Peer SKU exact receipt changed")
        return dict(primary_sha256=request["primary"]["sha256"],receipt=entry["receipt"],sha256=entry["sha256"])


def maybe_profile(run):
    try:
        return _maybe_profile(run)
    except FileNotFoundError as error:
        if error.filename != str(run/"speed"/REQUEST):
            print(f"Exact profile unavailable: {error}",flush=True)
    except (OSError,KeyError,TypeError,ValueError,RuntimeError) as error:
        print(f"Exact profile unavailable: {error}",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("arm",))
    cli.add_argument("--run",type=Path,required=True)
    arm(cli.parse_args().run.resolve())
