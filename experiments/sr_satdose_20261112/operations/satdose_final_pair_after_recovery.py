"""Submit or execute the fixed final MAIN pair after the independent 1771182 recovery audit.

The original release and wave-05 incident remain immutable. The only predecessor
substitution is the independently verified recovery certificate for 11032/T1/16.
Run on the cluster. --launch requires CPU isolation and the actual audit digest;
--inspect is read-only. Workers take the digest bound into their Slurm command.
"""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path("/projects/_ssd/varunssd/louis-ssvc/sr_satdose_20261112/prepared_data_v1")
BATCH = ROOT / "execution_releases/parallel_main_v1"
RECOVERY = ROOT / "execution_releases/main_recovery_1771182_v1"
DEPLOY = RECOVERY / "final_operator"
OPERATOR = DEPLOY / "satdose_final_pair_after_recovery.py"
SHELL = DEPLOY / "run_final_pair_after_recovery.sh"
BINDING = RECOVERY / "FINAL_PAIR_BINDING.json"
AUDIT = RECOVERY / "INDEPENDENT_AUDIT.json"
ORIGINAL = ROOT / "external_parallel_main_v1"
RELEASE = BATCH / "RELEASE.json"
RELEASE_SHA = "6f9117817ab521bfa9ace0bc0bf8dfce1de0098865f7e1b051a84f75d11eed33"
ORIGINAL_PAIR_SHA = "9b64ee259cac6020361da94e2856eab1c7ff5db89899edf542e3c7c86312d297"
SUBMITTER = "operations/satdose_launch_parallel_main.py"
SUBMITTER_SHA = "28d3e0785d834e35a3119d8af4f5e5d7fffdc70b1ad8e277b476cb0d0efd0989"
ARRAY_READER = RECOVERY / "submit_array_v1/satdose_submit_main_recovery_1771182.py"
ARRAY_READER_SHA = "5d4fb2d01de228ed3359538a8fed90f34d135696a72e6629853e3a758dec891b"
CONTROL = "execution/parallel_main_control.py"
AUDITOR = "operations/satdose_audit_parallel_main.py"
SHELL_SHA = "f0c47a97a8cdb4ab7af1b1a5c45fb2c7e019ecaa732c1c7782c8ebb9d02ba999"
SEEDS = (11031, 11032)
FAILED = "11032/T1/16"
PEER = "11031/T1/16"
ORIGINAL_JOBS = {"11031": 1771181, "11032": 1771182}
AUDIT_FIELDS = (
    "release",
    "terminal",
    "incident",
    "authorization",
    "recovery_result",
    "original_peer_result",
    "records",
    "retained_interrupted_begin",
)


def require(ok, message):
    if not ok:
        raise ValueError("Final MAIN recovery: " + message)


def sha(path):
    require(path.resolve(strict=True) == path and path.is_file(), "Noncanonical file " + str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ref(path):
    return {"path": str(path.relative_to(ROOT)), "sha256": sha(path)}


def reference_path(value):
    require(isinstance(value, dict) and set(value) == {"path", "sha256"}, "Invalid file reference")
    rel = Path(value["path"])
    require(not rel.is_absolute() and ".." not in rel.parts, "Reference outside evidence root")
    p = ROOT / rel
    require(ref(p) == value, "Reference changed: " + str(p))
    return p


def read(path):
    return json.loads(path.read_bytes())


def import_source(name, path, digest):
    require(path.resolve(strict=True) == path and name not in sys.modules, "Invalid source module")
    source = path.read_bytes()
    require(hashlib.sha256(source).hexdigest() == digest, "Source changed: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        exec(compile(source, str(path), "exec"), mod.__dict__)
    except BaseException:
        del sys.modules[name]
        raise
    return mod


def audit_identity(report, release_ref):
    require(
        report.get("schema") == "sr-satdose-main-recovery-audit-v1"
        and report.get("status") == "MAIN_RECOVERY_ENDPOINT_INDEPENDENTLY_VERIFIED"
        and report.get("key") == FAILED
        and report.get("release") == release_ref
        and report.get("original_job_id") == 1771182
        and type(report.get("recovery_job_id")) is int
        and report["recovery_job_id"] > 0
        and report["recovery_job_id"] not in ORIGINAL_JOBS.values()
        and report.get("responses") == 256
        and report.get("unknown") == 0
        and report.get("original_completed") == 86
        and report.get("new_completed") == 170
        and report.get("assigned") == 256
        and report.get("interrupted_original_attempts") == 1
        and report.get("rows_sha256") == report["records"]["sha256"],
        "Incomplete, foreign, or unsuccessful recovery audit",
    )


def checked_audit(digest):
    require(
        re.fullmatch("[0-9a-f]{64}", digest or "") and sha(AUDIT) == digest,
        "Incorrect independent audit digest",
    )
    report = read(AUDIT)
    release_ref = ref(RELEASE)
    require(release_ref["sha256"] == RELEASE_SHA, "Original parallel release changed")
    audit_identity(report, release_ref)
    for key in AUDIT_FIELDS:
        reference_path(report[key])
    peer = ROOT / "main_control/start-11031/T1/step-016/RESULT.json"
    require(report["original_peer_result"] == ref(peer), "Healthy peer result changed")
    return report


def binding_value(audit_sha):
    checked_audit(audit_sha)
    require(
        Path(__file__).resolve(strict=True) == OPERATOR and sha(SHELL) == SHELL_SHA,
        "Incorrect final operator deployment",
    )
    return dict(
        schema="sr-satdose-final-pair-after-1771182-v1",
        release=ref(RELEASE),
        independent_audit=ref(AUDIT),
        original_wave_pair=ref(BATCH / "wave-05/PAIR.json"),
        sources={"operator": ref(OPERATOR), "launcher": ref(SHELL)},
        wave=6,
        arm="T1",
        step=24,
        seeds=list(SEEDS),
        responses_per_lane=1952,
    )


def check_binding(digest):
    require(
        re.fullmatch("[0-9a-f]{64}", digest or "") and sha(BINDING) == digest,
        "Incorrect final binding digest",
    )
    b = read(BINDING)
    require(
        b == binding_value(b["independent_audit"]["sha256"])
        and b["original_wave_pair"]["sha256"] == ORIGINAL_PAIR_SHA,
        "Final binding differs from original and recovery evidence",
    )
    return b


def checked_prior_wave(controller, m, observed, release_ref, previous):
    d = BATCH / "wave-05"
    pair_ref = m.ref(d / "PAIR.json")
    require(pair_ref["sha256"] == ORIGINAL_PAIR_SHA, "Original failed pair changed")
    pair = observed.json(pair_ref)
    controller.validate_pair(pair, release_ref, 5)
    require(
        pair["jobs"] == ORIGINAL_JOBS and pair["previous_results"] == previous,
        "Original failed pair identity or predecessor chain differs",
    )
    released_ref = m.ref(d / "RELEASE_RESULT.json")
    released = observed.json(released_ref)
    controller.validate_released(released, pair, pair_ref)
    controller.verify_scheduler_publication(m, pair, released)
    return pair_ref, released_ref


def recovered_process(m, observed, report, ids):
    result = observed.json(report["recovery_result"])
    require(
        result["job_id"] == report["recovery_job_id"]
        and result["original_job_id"] == 1771182
        and result["release"] == report["release"]
        and result["terminal"] == report["terminal"]
        and result["status"] == "MAIN_ENDPOINT_RECOVERY_COMPLETE",
        "Recovery result changed",
    )
    for key in ("close", "endpoint_binding"):
        observed.ref(result[key])
    receipt = observed.json(result["receipt"])
    records = observed.json(report["records"])
    require(
        len(records) == len(receipt["complete_files"]) == len(ids)
        and receipt["interrupted_begin"] == report["retained_interrupted_begin"],
        "Incomplete merged recovery records",
    )
    for index, (rid, row, complete_ref) in enumerate(
        zip(ids, records, receipt["complete_files"], strict=True)
    ):
        job = 1771182 if index < 86 else result["job_id"]
        require(
            row["request_id"] == rid
            and row["job_id"] == job
            and row["complete_sha256"] == complete_ref["sha256"],
            "Recovery row changed",
        )
        path = observed.ref(complete_ref)
        complete = m.read(path)
        require(
            complete["request_id"] == rid
            and row["native_capture_sha256"] == complete["native_capture_sha256"],
            "Recovery capture differs from audited row",
        )
        observed.path(Path(complete["native_capture_path"]), complete["native_capture_sha256"])
        observed.path(path.with_name(path.name.replace(".COMPLETE.json", ".BEGIN.json")))
    for stream in receipt["raw_parts"] + receipt["accounting_parts"]:
        observed.ref(stream)
    observed.tree(RECOVERY / "run")
    return result["process_identity"]


def derive_predecessors(
    original_previous,
    controller,
    auditor,
    m,
    release_ref,
    terminal,
    registry,
    wave,
    slots,
    binding_sha,
):
    require(wave == 6, "Overlay only supports the last wave")
    binding = check_binding(binding_sha)
    observed, previous, processes = original_previous(m, release_ref, terminal, registry, 5, slots)
    observed.ref(ref(BINDING))
    for source in binding["sources"].values():
        observed.ref(source)
    report = observed.json(binding["independent_audit"])
    require(report["terminal"] == terminal.receipt, "Recovery audit used a different terminal")
    for field in AUDIT_FIELDS:
        observed.ref(report[field])
    pair_ref, released_ref = checked_prior_wave(controller, m, observed, release_ref, previous)
    freeze = observed.json(m.ref(registry.freeze_path))
    rows = m.tx.rows(observed.ref(freeze["artifacts"]["main_manifest"]))
    groups = m.evaluation.validate_manifest(rows, "MAIN")
    for seed in SEEDS:
        key = (seed, "T1", 16)
        selected = groups[key]
        ids = [row["request_id"] for row in selected]
        digest = m.backend.object_sha(ids)
        require(len(set(ids)) == len(ids) == 256, "Invalid predecessor manifest")
        if seed == 11031:
            meta = auditor.endpoint_metadata(
                m,
                terminal,
                observed,
                key,
                slots[PEER],
                1771181,
                release_ref,
                pair_ref,
                released_ref,
                len(ids),
                digest,
            )
            auditor.evaluate_endpoint(
                m,
                observed,
                meta,
                observed.ref(freeze["artifacts"]["config"]),
                registry.freeze_path,
                selected,
            )
            observed.tree(slots[PEER])
            require(meta["result"] == report["original_peer_result"], "Different successful peer")
            previous[PEER] = meta["result"]
            identities = [meta["process_identity"]]
        else:
            require(
                digest == report["ordered_request_ids_sha256"], "Recovered request order changed"
            )
            require(not (slots[FAILED] / "RESULT.json").exists(), "Unexpected original completion")
            original_claim = observed.json(m.ref(slots[FAILED] / "CLAIM.json"))
            require(
                original_claim["job_id"] == 1771182 and original_claim["pair"] == pair_ref,
                "Original interrupted claim changed",
            )
            observed.tree(slots[FAILED])
            previous[FAILED] = binding["independent_audit"]
            identities = [
                original_claim["process_identity"],
                recovered_process(m, observed, report, ids),
            ]
        for identity in identities:
            require(identity not in processes, "Reused predecessor process")
            processes.append(identity)
    observed.stable()
    return observed, previous, processes


def require_failed_allocation(rows, qos):
    records = [r.split("|") for r in rows.splitlines() if r.strip()]
    require(
        len(records) == 4 and all(len(r) == 7 for r in records), "Invalid original job accounting"
    )
    by_id = {r[0]: r for r in records}
    job = "1771182"
    require(
        set(by_id) == {job, job + ".0", job + ".extern", job + ".batch"},
        "Incomplete original job accounting",
    )
    require(
        by_id[job][1:]
        == ["LH-SATDOSE-MAIN-11032-T1-s16", "FAILED", "0:15", "rose", qos, "cluster02"],
        "Original terminal accounting changed",
    )
    require(
        by_id[job + ".extern"][2:4] == ["COMPLETED", "0:0"]
        and all(
            by_id[job + s][2].split(" by ", 1)[0] == "CANCELLED" and by_id[job + s][3] == "0:15"
            for s in (".batch", ".0")
        ),
        "Original cancellation evidence changed",
    )


def configure_submitter(submitter, binding_sha, binding):
    release = read(RELEASE)
    auditor = submitter.load(
        ORIGINAL / AUDITOR, release["parallel_sources"][AUDITOR], "final_prior_audit"
    )
    original_finished = submitter.verify_finished_jobs
    original_command = submitter.intended_command
    original_preflight = submitter.endpoint_preflight
    original_measure = submitter.measure_capacity
    submitter.LAUNCHER = str(SHELL)
    submitter.CONTROL = str(OPERATOR)

    def measure_capacity():
        try:
            return original_measure()
        except ValueError as exc:
            if str(exc) != "Unresolved or duplicate queue job":
                raise
        reader = submitter.load(ARRAY_READER, ARRAY_READER_SHA, "final_array_capacity")
        observed = reader.array_aware_capacity(submitter)
        ready = observed["free_slots"] >= len(SEEDS) and observed["gpu_headroom"] >= 2 * len(SEEDS)
        return dict(observed, status="CAPACITY_READY" if ready else "CAPACITY_DEFERRED")

    def finished(wave, release_ref):
        require(wave == 6, "Final launcher cannot submit earlier waves")
        original_finished(5, release_ref)
        auditor.accounting(1771181, 11031, "T1", 16)
        output = submitter.observed(
            [
                "sacct",
                "-j",
                "1771182",
                "-nP",
                "-o",
                "JobIDRaw,JobName%160,State%40,ExitCode,Account%50,QOS%80,Partition",
            ]
        )
        require_failed_allocation(output, submitter.QOS)
        checked_audit(binding["independent_audit"]["sha256"])

    def command(seed, wave, release_ref):
        require(wave == 6 and seed in SEEDS, "Invalid submission target")
        return [*original_command(seed, wave, release_ref), binding_sha]

    def preflight(seed, wave, release_ref):
        require(wave == 6 and seed in SEEDS, "Invalid CPU preflight target")
        report = original_preflight(seed, wave, release_ref)
        require(
            report["previous_results"][FAILED] == binding["independent_audit"],
            "CPU preflight did not authenticate recovery",
        )
        return report

    submitter.verify_finished_jobs = finished
    submitter.measure_capacity = measure_capacity
    submitter.intended_command = command
    submitter.endpoint_preflight = preflight


def configure_controller(binding_sha):
    b = check_binding(binding_sha)
    release = read(RELEASE)
    pins = release["parallel_sources"]
    c = import_source("satdose_final_original_control", ORIGINAL / CONTROL, pins[CONTROL])
    auditor = import_source("satdose_final_original_auditor", ORIGINAL / AUDITOR, pins[AUDITOR])
    original_previous = c.previous_endpoints

    def previous(m, r, terminal, registry, wave, slots):
        return derive_predecessors(
            original_previous, c, auditor, m, r, terminal, registry, wave, slots, binding_sha
        )

    c.previous_endpoints = previous
    return c, b


def ready_to_run(controller, binding, seed, job, spool):
    require(
        spool is not None and sha(spool.resolve(strict=True)) == SHELL_SHA,
        "Scheduler script differs from verified final launcher",
    )
    d = BATCH / "wave-06"
    pair = read(d / "PAIR.json")
    controller.validate_pair(pair, binding["release"], 6, seed, job)
    require(
        pair["previous_results"][FAILED] == binding["independent_audit"],
        "Different recovery audit in pair",
    )
    for _ in range(150):
        controller.wave_healthy(6)
        published = d / "RELEASE_RESULT.json"
        if published.is_file():
            controller.validate_released(read(published), pair, ref(d / "PAIR.json"))
            return
        time.sleep(2)
    raise RuntimeError("Final paired release still unconfirmed")


def endpoint(args):
    digest = args.binding_sha256 or os.environ.get("SATDOSE_FINAL_BINDING_SHA256")
    c, binding = configure_controller(digest)
    require(
        args.release_receipt == RELEASE
        and args.release_sha256 == RELEASE_SHA
        and args.start_seed in SEEDS
        and args.arm == "T1"
        and args.step == 24,
        "Only the original two final endpoints may run",
    )
    if args.wait_for_release:
        ready_to_run(c, binding, args.start_seed, os.environ.get("SLURM_JOB_ID"), args.batch_script)
        return None
    call = (RELEASE, RELEASE_SHA, args.start_seed, "T1", 24)
    if args.execute:
        return c.execute(*call)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU preflight needs CPU isolation")
    ctx = c.preflight(*call)
    return dict(
        status="MAIN_PARALLEL_PREFLIGHT_COMPLETE",
        start_seed=args.start_seed,
        arm="T1",
        step=24,
        responses=ctx["count"],
        previous_results=ctx["previous_results"],
        permission="NO_MODEL_CALLS",
    )


def scheduler(args):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "Scheduler needs CPU isolation")
    b = binding_value(args.audit_sha256)
    require(b["original_wave_pair"]["sha256"] == ORIGINAL_PAIR_SHA, "Wrong interrupted pair")
    submitter = import_source(
        "satdose_original_final_submitter", ORIGINAL / SUBMITTER, SUBMITTER_SHA
    )
    if args.inspect and not BINDING.exists():
        require(not (BATCH / "wave-06").exists(), "Final wave exists without recovery binding")
        return {"status": "WAVE_ABSENT_NOT_RETRY_AUTHORITY", "wave": 6}
    if not BINDING.exists():
        with contextlib.suppress(FileExistsError):
            submitter.put(BINDING, b)
    require(read(BINDING) == b, "Existing immutable final binding differs")
    binding_sha = sha(BINDING)
    configure_submitter(submitter, binding_sha, b)
    inspection = submitter.inspect_wave(6)
    if args.inspect:
        return inspection
    if inspection["status"] == "WAVE_RELEASE_CONFIRMED":
        require(
            read(BATCH / "wave-06/PAIR.json")["previous_results"][FAILED] == b["independent_audit"],
            "Released final wave belongs to a different recovery",
        )
        return {"result": inspection["result"]}
    require(
        inspection["status"] == "WAVE_ABSENT_NOT_RETRY_AUTHORITY",
        "Final pair has a partial submission; refusing duplicate submission",
    )
    os.environ["SATDOSE_FINAL_BINDING_SHA256"] = binding_sha
    release = read(RELEASE)
    original = read(reference_path(release["original_train_release"]))
    manifest = read(reference_path(release["terminal_manifest"]))
    return submitter.remote_launch(
        dict(
            mode="launch",
            wave=6,
            sources=original["sources"],
            execution_sources=original["execution_sources"],
            external_sources=release["external_sources"],
            parallel_sources=release["parallel_sources"],
            terminal_manifest=manifest,
        )
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    for name in ("launch", "inspect", "execute", "wait-for-release"):
        mode.add_argument("--" + name, action="store_true")
    parser.add_argument("--audit-sha256")
    parser.add_argument("--binding-sha256")
    parser.add_argument("--batch-script", type=Path)
    parser.add_argument("--release-receipt", type=Path)
    parser.add_argument("--release-sha256")
    parser.add_argument("--start-seed", type=int)
    parser.add_argument("--arm")
    parser.add_argument("--step", type=int)
    args = parser.parse_args(argv)
    try:
        result = scheduler(args) if args.launch or args.inspect else endpoint(args)
    except Exception as exc:
        print(
            json.dumps(
                dict(
                    status="FINAL_PAIR_NEEDS_REVIEW", error_type=type(exc).__name__, error=str(exc)
                ),
                sort_keys=True,
            ),
            flush=True,
        )
        return 2
    if result is not None:
        print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
    return 3 if isinstance(result, dict) and "deferred" in result else 0


if __name__ == "__main__":
    raise SystemExit(main())
