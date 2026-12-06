#!/usr/bin/env python3
"""Verify the two physical attempts for MAIN 11032/T1/16 and their ordered final merge.

This CPU operation consumes the original immutable rows, the failed attempt and
one approved recovery. The original incomplete request remains a cost/incident
record. All scientific records identify their actual generating Slurm job.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path("/projects/_ssd/varunssd/louis-ssvc/sr_satdose_20261112/prepared_data_v1")
RECOVERY = ROOT / "execution_releases/main_recovery_1771182_v1"
OLD_KEY = (11032, "T1", 16)
KEY = "11032/T1/16"
OLD_JOB = 1771182
PEER_JOB = 1771181
INTERRUPTED = 86  # zero-based position of the single BEGIN without CAPTURE
LEGACY_SHA = "7f835b7c96e2d73e7297f1f666566a8f09335ef3323d4311661edea7258a5488"
ENDPOINT_STATUS = "MAIN_RECOVERY_ENDPOINT_INDEPENDENTLY_VERIFIED"
FINAL_STATUS = "MAIN_ALL_13760_CAPTURES_VERIFIED_WITH_PRESERVED_INTERRUPTED_ATTEMPT"
RECOVERY_JOB_NAME = "LH-SATDOSE-MAIN-11032-T1-s16-R1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def legacy():
    name = "satdose_audit_parallel_main.py"
    p = ROOT / "external_parallel_main_v1/operations" / name
    if Path(__file__).resolve().parent != RECOVERY:
        p = Path(__file__).resolve().with_name(name)
    require(
        p.resolve(strict=True) == p and hashlib.sha256(p.read_bytes()).hexdigest() == LEGACY_SHA,
        "Original audit implementation differs",
    )
    spec = importlib.util.spec_from_file_location("satdose_original_main_audit", p)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def verified_file(a, obs, ref, expected):
    require(ref["path"] == str(expected.relative_to(ROOT)), f"Relocated artifact {expected}")
    path = obs.path(expected, ref["sha256"])
    if "bytes" in ref:
        require(path.stat().st_size == ref["bytes"], "Artifact size differs")
    return path


def stable_output(a, p, data):
    if p.exists():
        require(a.ordinary(p).read_bytes() == data, f"Occupied output differs: {p}")
        return
    with tempfile.NamedTemporaryFile(dir=p.parent, prefix=".audit-", delete=False) as out:
        tmp = Path(out.name)
        try:
            out.write(data)
            out.flush()
            os.fsync(out.fileno())
            try:
                os.link(tmp, p)
            except FileExistsError:
                require(a.ordinary(p).read_bytes() == data, f"Concurrent output differs: {p}")
            fd = os.open(p.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
        finally:
            tmp.unlink()


def canonical_ref(ref):
    return {"path": ref["path"], "sha256": ref["sha256"]}


def attempt_inventory(directory, ids, orphan=None):
    wanted = {
        hashlib.sha256(rid.encode()).hexdigest() + suffix
        for rid in ids
        for suffix in (".BEGIN.json", ".CAPTURE.json", ".COMPLETE.json")
    }
    if orphan is not None:
        wanted.add(hashlib.sha256(orphan.encode()).hexdigest() + ".BEGIN.json")
    actual = {
        str(p.relative_to(directory))
        for p in directory.rglob("*")
        if p.name.endswith((".BEGIN.json", ".CAPTURE.json", ".COMPLETE.json", ".ERROR.json"))
        or p.name in ("HOLD.json", "ERROR.json")
    }
    require(actual == wanted, "Missing, orphan, duplicate or failed attempt evidence")


def scheduler(a, job, name, *, failed=False):
    command = [
        "sacct",
        "-j",
        str(job),
        "-nP",
        "--format=JobIDRaw,State%40,ExitCode,JobName%120,Account%40,QOS%80,Partition,User,Start,End,NodeList,ReqTRES%160,AllocTRES%160",
    ]
    run = subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
        env={k: v for k, v in os.environ.items() if k != "SLURM_CLUSTERS"},
    )
    require(not run.stderr.strip(), "Slurm accounting emitted a warning")
    if not failed:
        rows = a.scheduler_rows(run.stdout, job, name)
    else:
        require(job == OLD_JOB, "Unexpected failed job")
        rows = failed_scheduler_rows(a, run.stdout, name)
    return {"argv": command, "rows": rows}


def failed_scheduler_rows(a, text, name):
    rows = [line.split("|") for line in text.splitlines() if line.strip()]
    require(all(len(row) == 13 for row in rows), "Malformed failed accounting")
    keyed = {r[0]: r for r in rows}
    job = str(OLD_JOB)
    a.exact_membership(
        [job, job + ".batch", job + ".0", job + ".extern"],
        [r[0] for r in rows],
        "Failed Slurm job and steps",
    )
    parent = keyed[job]
    require(
        parent[1:8] == ["FAILED", "0:15", name, "rose", a.QOS, "cluster02", "varun024"]
        and keyed[job + ".extern"][1:3] == ["COMPLETED", "0:0"],
        "Original failure changed",
    )
    for suffix in (".batch", ".0"):
        r = keyed[job + suffix]
        require(r[1].split(" by ")[0] == "CANCELLED" and r[2] == "0:15", "Unknown failed step")
    for r in rows:
        require(
            r[10] == parent[10] and all(x not in ("", "None", "Unknown") for x in r[8:11]),
            "Original scheduler time/node missing",
        )
    for val in parent[11:13]:
        tres = dict(x.split("=", 1) for x in val.split(","))
        require(
            all(
                tres.get(k) == v
                for k, v in {
                    "cpu": "8",
                    "node": "1",
                    "gres/gpu": "2",
                    "gres/gpu:pro6000": "2",
                }.items()
            ),
            "Original resources changed",
        )
    return rows


def score(a, e, scorer, seed_for, source, row, complete_ref, case, inp, ep, frozen):
    """Use the pinned primary MAIN scorer, preserving the exact native inputs."""
    require(
        source["panel"] == "list8"
        and source["seed"]
        == seed_for(2026110301, "eval", "b0", source["panel"], source["root_id"], source["draw"]),
        "Recovered endpoint CRN/panel differs",
    )
    task, audit = case["task"], case["audit"]
    require(audit.get("native_J_applicable") is True, "Unexpected primary native J applicability")
    value = scorer.score_one(source, row, case, inp)
    value["native_score"] = scorer.native_score(
        row["full_text"],
        task["world"],
        task["query"],
        finished=row["finish_reason"] in ("balanced", "eos"),
        finish_reason=row["finish_reason"],
    )
    value.update(
        native_J_applicable=True,
        policy_sha256=ep["policy_sha256"],
        reference_sha256=ep["reference_sha256"],
        design_freeze_sha256=frozen,
        original_complete=complete_ref,
        native_capture_path=row["native_capture_path"],
        native_capture_sha256=row["native_capture_sha256"],
    )
    value["S_and_A"] = value["S_hit"] * value["A"]
    _, selection = e.core.parse_selected(row["full_text"], row["finish_reason"])
    value["source_class"] = e.core.source_class(
        selection, e.core.geometry(task, audit, source["panel"])
    )
    value["strict_metrics"] = {
        k: value[k] for k in ("A", "S_hit", "S_known", "B_hit", "B_known", "json_valid")
    }
    value["eos_single_brace_sensitivity"] = None
    return value


def read_events(events, rows, selected, interrupted=None):
    require(
        len(events) == 2 * len(rows) + (interrupted is not None), "Actual attempt counts differ"
    )
    for i, (row, src) in enumerate(zip(rows, selected, strict=True)):
        for j, (kind, n) in enumerate(
            (("completion_attempts", 1), ("generated_tokens", len(row["tokens"])))
        ):
            event = events[2 * i + j]
            require(
                event["kind"] == kind
                and type(event["count"]) is int
                and event["count"] == n
                and event["metadata"]["group_seed"] == src["seed"],
                "Native accounting differs",
            )
    if interrupted is not None:
        event = events[-1]
        require(
            event["kind"] == "completion_attempts"
            and type(event["count"]) is int
            and event["count"] == 1
            and event["metadata"]["group_seed"] == interrupted["seed"],
            "Original interrupted attempt missing",
        )


def context(a, release_sha):
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU-only audit required")
    require(Path(__file__).resolve().parent == RECOVERY, "Unexpected audit deployment")
    c, m, release, terminal, planner = a.release_module(release_sha)
    m._hold_free()
    obs = m.TA.Observed(ROOT)
    for rel, sha in release["parallel_sources"].items():
        obs.path(a.EXTERNAL / rel, sha)
    freeze_path = obs.path(ROOT / "DESIGN_FREEZE.json", m.FREEZE_SHA)
    freeze = m.read(freeze_path)
    config = obs.ref(freeze["artifacts"]["config"])
    manifest = obs.ref(freeze["artifacts"]["main_manifest"])
    require(freeze["artifacts"]["main_manifest"]["sha256"] == a.MANIFEST_SHA, "Unexpected manifest")
    plan = planner.build_plan(manifest)
    require(plan == obs.json(release["plan"]), "Parallel plan differs")
    rows = list(m.evaluation.core.read_jsonl(manifest))
    groups = m.evaluation.validate_manifest(rows, "MAIN")
    return c, m, terminal, obs, freeze_path, freeze, config, plan, rows, groups


def read_recovery(a, ctx, args):
    c, m, terminal, obs, _freeze_path, freeze, config, _plan, _all_rows, groups = ctx
    job = args.recovery_job_id
    require(type(job) is int and job > 0 and job not in (OLD_JOB, PEER_JOB), "Invalid recovery job")
    rel = m.ref(a.RELEASE)
    require(rel["sha256"] == args.release_sha256, "Original MAIN release changed")
    old = ROOT / "main_control/start-11032/T1/step-016"
    peer = ROOT / "main_control/start-11031/T1/step-016"
    run = RECOVERY / "run"
    obs.tree(old)
    obs.tree(run)
    iref = m.ref(RECOVERY / "INCIDENT.json")
    aref = m.ref(RECOVERY / "AUTHORIZATION.json")
    require(
        iref["sha256"] == args.incident_sha256 and aref["sha256"] == args.authorization_sha256,
        "External incident/authorization pin mismatch",
    )
    incident = obs.json(iref)
    auth = obs.json(aref)
    ids = [r["request_id"] for r in groups[OLD_KEY]]
    selected = groups[OLD_KEY]
    require(
        len(ids) == len(set(ids)) == 256 and len(incident["requests"]) == 256,
        "Frozen allocation mismatch",
    )
    selection = dict(start_seed=11032, arm="T1", step=16)
    admission_ref = m.ref(RECOVERY / "ADMISSION.json")
    admission = obs.json(admission_ref)
    require(
        incident["job_id"] == OLD_JOB
        and incident["endpoint"] == selection
        and canonical_ref(incident["release"]) == rel
        and incident["frozen_manifest"]["sha256"] == a.MANIFEST_SHA,
        "Wrong incident or original source",
    )
    require(
        auth.get("failed_job") == OLD_JOB
        and auth.get("retry_interrupted_request") is True
        and auth.get("request_id") == ids[INTERRUPTED]
        and auth.get("seed", selected[INTERRUPTED]["seed"]) == selected[INTERRUPTED]["seed"]
        and admission["selection"] == selection
        and admission["failed_job"] == OLD_JOB
        and admission["release"] == rel
        and admission["incident"] == iref
        and admission["authorization"] == aref,
        "Unapproved recovery request",
    )
    oldfiles = incident["original_files"]
    require(
        set(oldfiles) == {str(p.relative_to(old)) for p in old.rglob("*") if p.is_file()},
        "Original attempt file inventory changed",
    )
    for name, ref in oldfiles.items():
        verified_file(a, obs, ref, old / name)
    for i, (src, expected) in enumerate(zip(selected, incident["requests"], strict=True)):
        require(
            expected["ordinal_1based"] == i + 1
            and expected["request_id"] == ids[i]
            and expected["seed"] == src["seed"],
            "Incident order or draw seed differs",
        )
        kinds = (
            ("BEGIN", "CAPTURE", "COMPLETE")
            if i < INTERRUPTED
            else (("BEGIN",) if i == INTERRUPTED else ())
        )
        require(set(expected["records"]) == set(kinds), "Unexpected incident suffix allocation")
        for kind in kinds:
            fn = a.digest(ids[i].encode()) + "." + kind + ".json"
            require(
                expected["records"][kind] == oldfiles["endpoint/" + fn],
                "Inconsistent incident file provenance",
            )
    orphan = canonical_ref(incident["requests"][INTERRUPTED]["records"]["BEGIN"])
    peer_ref = m.ref(peer / "RESULT.json")
    failed_claim_ref = m.ref(old / "CLAIM.json")
    require(
        peer_ref == canonical_ref(incident["peer_result"])
        and failed_claim_ref == canonical_ref(incident["failed_claim"]),
        "Incident job or peer substitution",
    )
    peer_result = obs.json(peer_ref)
    failed_claim = obs.json(failed_claim_ref)
    pairpath = c.wave_directory(5)
    pairref = m.ref(pairpath / "PAIR.json")
    pair = obs.json(pairref)
    relref = m.ref(pairpath / "RELEASE_RESULT.json")
    released = obs.json(relref)
    c.validate_pair(pair, rel, 5)
    c.validate_released(released, pair, pairref)
    c.verify_scheduler_publication(m, pair, released)
    require(
        pair["jobs"] == {"11031": PEER_JOB, "11032": OLD_JOB}
        and peer_result["job_id"] == PEER_JOB
        and peer_result["status"] == "MAIN_ENDPOINT_COMPLETE"
        and peer_result["responses"] == len(ids)
        and failed_claim["job_id"] == OLD_JOB
        and failed_claim["release"] == rel
        and failed_claim["pair"] == pairref
        and failed_claim["released"] == relref
        and failed_claim["output"] == str(old / "endpoint")
        and failed_claim["terminal"] == terminal.receipt,
        "Unverified failed lane, peer or wave",
    )
    resultref = m.ref(run / "RESULT.json")
    result = obs.json(resultref)
    require(
        result["status"] == "MAIN_ENDPOINT_RECOVERY_COMPLETE"
        and (result["start_seed"], result["arm"], result["step"]) == OLD_KEY
        and result["job_id"] == job
        and result["original_job_id"] == OLD_JOB
        and result["release"] == rel
        and result["terminal"] == terminal.receipt
        and result["process_identity"] != failed_claim["process_identity"],
        "Recovery result/identity differs",
    )
    boundref = m.ref(run / "ENDPOINT_BINDING.json")
    binding = obs.json(boundref)
    oldbindingref = m.ref(old / "ENDPOINT_BINDING.json")
    oldbinding = obs.json(oldbindingref)
    require(
        result["endpoint_binding"] == boundref
        and result["receipt"] == m.ref(run / "endpoint/RECEIPT.json")
        and result["close"] == m.ref(run / "CLOSE.json"),
        "Recovery result references differ",
    )
    receipt = obs.json(result["receipt"])
    close = obs.json(result["close"])
    claim = obs.json(m.ref(run / "CLAIM.json"))
    submission_ref = m.ref(RECOVERY / "RELEASE.json")
    submission = obs.json(submission_ref)
    require(
        submission["job_id"] == job
        and submission["job_name"] == RECOVERY_JOB_NAME
        and submission["admission"] == admission_ref
        and claim["recovery_submission"] == submission_ref
        and verified_file(a, obs, submission["launcher"], RECOVERY / "run_main_recovery_1771182.sh")
        and all(
            submission["resources"].get(k) == v
            for k, v in {
                "cpu": "8",
                "mem": "66G",
                "node": "1",
                "gres/gpu": "2",
                "gres/gpu:pro6000": "2",
            }.items()
        ),
        "Recovery submission or resource mismatch",
    )
    require(
        submission["submit_intent"] == m.ref(RECOVERY / "SUBMIT_INTENT.json"),
        "Relocated submission intent",
    )
    intent = obs.json(submission["submit_intent"])
    require(
        intent["admission"] == admission_ref and intent["launcher"] == submission["launcher"],
        "Recovery submit intent mismatch",
    )
    require(
        claim["job_id"] == job
        and claim["original_job_id"] == OLD_JOB
        and claim["selection"] == selection
        and claim["process_identity"] == result["process_identity"]
        and claim["release"] == rel
        and claim["recovery_admission"]
        == result["recovery_admission"]
        == receipt["recovery_admission"]
        == admission_ref
        and claim["output"] == str(run / "endpoint")
        and claim["preserved"] == INTERRUPTED
        and claim["remaining"] == len(ids) - INTERRUPTED
        and claim["interrupted_request_id"] == ids[INTERRUPTED]
        and receipt["incident"] == iref
        and receipt["authorization"] == aref
        and result["responses"] == len(ids)
        and result["design_freeze_sha256"] == m.FREEZE_SHA
        and receipt["status"] == "RECOVERED_ENDPOINT_CAPTURE_COMPLETE",
        "Recovery authority or claim mismatch",
    )
    require(
        receipt["complete_files"]
        and len(receipt["complete_files"]) == len(ids)
        and receipt["responses"] == len(ids)
        and receipt["suffix_responses"] == len(ids) - INTERRUPTED
        and receipt["interrupted_begin"] == orphan
        and receipt["original_binding"] == oldbindingref
        and receipt["endpoint_binding_sha256"] == boundref["sha256"],
        "Recovery receipt population/bindings differ",
    )
    ep = m.evaluation._endpoint_binding(
        m.read(config), freeze, m.FREEZE_SHA, oldbinding, "MAIN", selected, ROOT
    )
    require(
        binding["endpoint"] == ep == receipt["endpoint_before"] == receipt["endpoint_after"]
        and binding["checkpoint"] == oldbinding["checkpoint"] == result["checkpoint"]
        and result["checkpoint"]["commit"]
        == terminal.audit_spec["trusted_commits"]["11032/T1"][15],
        "Recovery model/checkpoint differs",
    )
    require(
        {k: v for k, v in binding.items() if k != "execution_sources_sha256"}
        == {k: v for k, v in oldbinding.items() if k != "execution_sources_sha256"},
        "Recovery changed frozen binding",
    )
    controller = verified_file(
        a, obs, admission["controller"], RECOVERY / "satdose_recover_main_1771182.py"
    )
    modules = ("evaluation_runtime", "evaluation_loader", "training_state", "training_transaction")
    shared = {
        k: dict(
            path=str(terminal.package / "execution" / (k + ".py")),
            sha256=terminal.original["sources"]["execution/" + k + ".py"],
        )
        for k in modules
    }
    for folder, authority, identity in (
        (old, a.EXTERNAL / a.CONTROL, oldbinding),
        (run, controller, binding),
    ):
        authority_source = dict(path=str(authority), sha256=m.sha(authority))
        runtime = obs.json(m.ref(folder / "endpoint/EVALUATION_RUNTIME.json"))
        require(
            runtime["endpoint"] == ep
            and runtime["requests"] == len(ids)
            and runtime["request_ids_sha256"] == identity["request_ids_sha256"]
            and runtime["authority_source"] == authority_source
            and runtime["execution_sources_sha256"]
            == identity["execution_sources_sha256"]
            == m.backend.object_sha(dict(shared, authority=authority_source))
            and runtime["design_freeze_sha256"] == m.FREEZE_SHA
            and runtime["optimizer_constructed"] is False
            and runtime["scheduler_constructed"] is False
            and runtime["authorization"]["terminal"] == terminal.receipt,
            "Physical runtime provenance differs",
        )
    require(
        obs.json(orphan)
        == dict(
            request_id=ids[INTERRUPTED],
            seed=selected[INTERRUPTED]["seed"],
            endpoint=ep,
            design_freeze_sha256=m.FREEZE_SHA,
            status="ATTEMPTED_UNKNOWN",
        ),
        "Interrupted BEGIN differs",
    )
    obs.tree(old / "endpoint")
    obs.tree(run / "endpoint")
    require(
        close["closed"] is True
        and close["attempted_requests"] == len(ids) - INTERRUPTED
        and all(
            close.get(k) == 0 and type(close[k]) is int
            for k in ("optimizer_steps", "scheduler_steps", "parameter_updates")
        ),
        "Recovery close shows incomplete generation or training",
    )
    raw_parts = [m.ref(d / "endpoint/RAW.jsonl") for d in (old, run)]
    accounting_parts = [m.ref(d / "endpoint/accounting.jsonl") for d in (old, run)]
    require(
        receipt["raw_parts"] == raw_parts and receipt["accounting_parts"] == accounting_parts,
        "Physical attempt streams differ",
    )
    artifacts = {
        k: obs.ref(freeze["artifacts"][k])
        for k in ("private_cases", "inputs", "images", "source_lock")
    }
    e = m.evaluation
    cases = e._index(e.core.read_jsonl(artifacts["private_cases"]), "case_id")
    inputs = e._index(e.core.read_jsonl(artifacts["inputs"]), "input_id")
    images = e._index(e.core.read_jsonl(artifacts["images"]), "image_file")
    scorer, seed_for, pins = e.load_scorers(
        artifacts["source_lock"], freeze["artifacts"]["source_lock"]["sha256"]
    )
    for path, sha in pins.items():
        obs.path(Path(path), sha)
    compact = []
    scores = []
    for i, (base, subset, refs) in enumerate(
        (
            (old, selected[:INTERRUPTED], receipt["complete_files"][:INTERRUPTED]),
            (run, selected[INTERRUPTED:], receipt["complete_files"][INTERRUPTED:]),
        )
    ):
        directory = base / "endpoint"
        begin = ids[INTERRUPTED] if i == 0 else None
        attempt_inventory(directory, [s["request_id"] for s in subset], begin)
        raw = list(e.core.read_jsonl(obs.ref(raw_parts[i])))
        events = list(e.core.read_jsonl(obs.ref(accounting_parts[i])))
        require(
            [row["request_id"] for row in raw] == [s["request_id"] for s in subset],
            "Physical raw order differs",
        )
        read_events(events, raw, subset, selected[INTERRUPTED] if i == 0 else None)
        if i == 1:
            require(close["accounting"] == events, "Recovery close accounting differs")
        for src, ref, row in zip(subset, refs, raw, strict=True):
            rid = src["request_id"]
            stem = a.digest(rid.encode())
            inp = inputs[src["input_id"]]
            case = cases[src["case_id"]]
            im = images[inp["image_file"]]
            require(
                inp["input_id"]
                == e.core.object_sha({k: v for k, v in inp.items() if k != "input_id"})
                and case["case_id"]
                == e.core.object_sha({k: case[k] for k in ("input_id", "task", "audit")})
                and case["input_id"] == inp["input_id"]
                and case["task"]["root_id"] == src["root_id"]
                and case["task"]["structure"] == src["structure"],
                "Frozen input/case identity mismatch",
            )
            obs.path(ROOT / inp["image_file"], im["png_sha256"])
            original = e._capture(ROOT, directory, ref, src, ep, m.FREEZE_SHA, inp, im)
            obs.ref(ref)
            obs.path(directory / (stem + ".BEGIN.json"))
            obs.path(directory / (stem + ".CAPTURE.json"), original["native_capture_sha256"])
            require(
                all(k in row and a.canonical(row[k]) == a.canonical(v) for k, v in original.items())
                and all(type(row.get(k)) is type(v) and row[k] == v for k, v in src.items())
                and row["scope"] == "MAIN"
                and row["suffix_text"] == row["generated_text"],
                "Physical raw content differs",
            )
            value = score(a, e, scorer, seed_for, src, row, ref, case, inp, ep, m.FREEZE_SHA)
            scores.append(value)
            compact.append(
                dict(
                    request_id=rid,
                    job_id=OLD_JOB if i == 0 else job,
                    complete_sha256=ref["sha256"],
                    native_capture_sha256=original["native_capture_sha256"],
                    score_sha256=a.digest(a.canonical(value)),
                )
            )
    a.exact_membership(ids, [r["request_id"] for r in compact], "Recovered response coverage")
    failed = scheduler(a, OLD_JOB, "LH-SATDOSE-MAIN-11032-T1-s16", failed=True)
    recovery = scheduler(a, job, RECOVERY_JOB_NAME)
    summary = e._summary(scores, "MAIN", ep)
    summary.update(
        evidence=dict(
            request_ids_sha256=a.digest(a.canonical(ids)),
            design_freeze_sha256=m.FREEZE_SHA,
            endpoint_binding_sha256=boundref["sha256"],
            manifest_sha256=a.MANIFEST_SHA,
            raw_parts=raw_parts,
            accounting_parts=accounting_parts,
        ),
        scorer_sources=pins,
    )
    record_data = a.canonical(compact) + b"\n"
    cert = dict(
        schema="sr-satdose-main-recovery-audit-v1",
        status=ENDPOINT_STATUS,
        key=KEY,
        release=rel,
        terminal=terminal.receipt,
        recovery_result=resultref,
        incident=iref,
        authorization=aref,
        original_peer_result=peer_ref,
        records={
            "path": str((RECOVERY / "RECOVERED_ROWS.json").relative_to(ROOT)),
            "sha256": a.digest(record_data),
        },
        retained_interrupted_begin=orphan,
        rows_sha256=a.digest(record_data),
        ordered_request_ids_sha256=a.digest(a.canonical(ids)),
        responses=len(ids),
        unknown=0,
        unknown_scope="unresolved technical captures only",
        interrupted_original_attempts=1,
        original_job_id=OLD_JOB,
        recovery_job_id=job,
        original_completed=INTERRUPTED,
        new_completed=len(ids) - INTERRUPTED,
        assigned=len(ids),
        original_accounting=failed,
        recovery_accounting=recovery,
        independent_summary=summary,
        auditor_sha256=a.digest(a.ordinary(Path(__file__).resolve()).read_bytes()),
    )
    terminal.stable()
    m._hold_free()
    obs.stable()
    return cert, compact


def merge_final(a, ctx, args, cert, recovered):
    c, m, terminal, obs, freeze_path, freeze, config, plan, all_rows, groups = ctx
    rel = m.ref(a.RELEASE)
    audit_ref = m.ref(RECOVERY / "INDEPENDENT_AUDIT.json")
    require(
        obs.json(audit_ref) == cert and obs.json(cert["records"]) == recovered,
        "Published independent recovery audit differs from fresh verification",
    )
    slots = m._existing_slots()
    a.exact_membership([m.endpoint_key(*key) for key in groups], list(slots), "MAIN endpoint slots")
    previous = {}
    jobs = {}
    metadata = {}
    waves = []
    records = []
    processes = set()
    for wave, (arm, step) in enumerate(a.WAVES):
        c.wave_healthy(wave)
        directory = c.wave_directory(wave)
        pair_ref = m.ref(directory / "PAIR.json")
        pair = obs.json(pair_ref)
        c.validate_pair(pair, rel, wave)
        require(pair["previous_results"] == previous, "Broken wave predecessor chain")
        released_ref = m.ref(directory / "RELEASE_RESULT.json")
        released = obs.json(released_ref)
        c.validate_released(released, pair, pair_ref)
        c.verify_scheduler_publication(m, pair, released)
        waves.append(dict(pair=pair_ref, released=released_ref, jobs=pair["jobs"]))
        if wave == 6:
            final_binding = m.ref(RECOVERY / "FINAL_PAIR_BINDING.json")
            bound = obs.json(final_binding)
            require(
                bound["independent_audit"] == audit_ref
                and bound["release"] == rel
                and bound["original_wave_pair"] == waves[5]["pair"]
                and (
                    bound["wave"],
                    bound["arm"],
                    bound["step"],
                    bound["seeds"],
                    bound["responses_per_lane"],
                )
                == (6, "T1", 24, list(a.SEEDS), 1952),
                "Final pair does not bind recovery audit and frozen wave",
            )
            for item in bound["sources"].values():
                obs.ref(item)
            waves[-1]["recovery_binding"] = final_binding
        for seed in a.SEEDS:
            key = (seed, arm, step)
            name = m.endpoint_key(*key)
            job = pair["jobs"][str(seed)]
            require(job not in jobs, "Job ID reused")
            held = obs.json(pair["held_refs"][str(seed)])["fields"]
            post = released["post_release"][str(seed)]["fields"]
            if wave == 6:
                expected = RECOVERY / "final_operator/run_final_pair_after_recovery.sh"
                require(
                    held["Command"].split()[0] == post["Command"].split()[0] == str(expected),
                    "Wrong recovery-aware final wave command",
                )
            if key == OLD_KEY:
                require(
                    job == OLD_JOB and args.recovery_job_id not in jobs,
                    "Wrong recovered wave identity",
                )
                jobs[job] = cert["original_accounting"]
                jobs[args.recovery_job_id] = cert["recovery_accounting"]
                previous[name] = audit_ref
                metadata[name] = dict(
                    job_id=job,
                    recovery_job_id=args.recovery_job_id,
                    independent_summary=cert["independent_summary"],
                    independent_audit=audit_ref,
                    result=cert["recovery_result"],
                )
                for ref in (m.ref(slots[name] / "CLAIM.json"), cert["recovery_result"]):
                    identity = a.canonical(obs.json(ref)["process_identity"])
                    require(identity not in processes, "Reused original/recovery process")
                    processes.add(identity)
                records.extend(recovered)
                continue
            jobs[job] = a.accounting(job, seed, arm, step)
            selected = groups[key]
            ids = [r["request_id"] for r in selected]
            meta = a.endpoint_metadata(
                m,
                terminal,
                obs,
                key,
                slots[name],
                job,
                rel,
                pair_ref,
                released_ref,
                len(ids),
                a.digest(a.canonical(ids)),
            )
            identity = a.canonical(meta["process_identity"])
            require(identity not in processes, "Process reused across endpoints")
            processes.add(identity)
            obs.tree(slots[name])
            previous[name] = meta["result"]
            metadata[name] = meta
            records.extend(a.evaluate_endpoint(m, obs, meta, config, freeze_path, selected))
    ids = [r["request_id"] for r in all_rows]
    a.exact_membership(ids, [r["request_id"] for r in records], "Merged responses")
    ordered = {r["request_id"]: r for r in records}
    require(a.digest(a.canonical(ids)) == a.FROZEN_IDS_SHA, "Frozen request order changed")
    terminal.stable()
    m._hold_free()
    require(m._existing_slots() == slots, "MAIN slot inventory changed during audit")
    for wave in range(len(a.WAVES)):
        c.wave_healthy(wave)
    obs.stable()
    return dict(
        status=FINAL_STATUS,
        release=rel,
        auditor_sha256=cert["auditor_sha256"],
        terminal=terminal.receipt,
        manifest=freeze["artifacts"]["main_manifest"],
        plan=plan,
        scheduler={str(k): v for k, v in jobs.items()},
        waves=waves,
        endpoints=metadata,
        rows=[ordered[i] for i in ids],
        recovery=cert,
        independent_audit=audit_ref,
        authority="READ_ONLY_AUDIT_NO_SUCCESSOR",
    )


def validate_final(a, bundle, args, source_sha):
    cert = bundle["recovery"]
    release_ref = dict(path=str(a.RELEASE.relative_to(ROOT)), sha256=args.release_sha256)
    require(
        bundle["status"] == FINAL_STATUS
        and bundle["authority"] == "READ_ONLY_AUDIT_NO_SUCCESSOR"
        and bundle["auditor_sha256"] == cert["auditor_sha256"] == source_sha
        and cert["release"] == bundle["release"] == release_ref
        and bundle["manifest"]["sha256"] == a.MANIFEST_SHA
        and cert["status"] == ENDPOINT_STATUS
        and cert["key"] == KEY
        and cert["incident"]
        == dict(
            path=str((RECOVERY / "INCIDENT.json").relative_to(ROOT)), sha256=args.incident_sha256
        )
        and cert["authorization"]
        == dict(
            path=str((RECOVERY / "AUTHORIZATION.json").relative_to(ROOT)),
            sha256=args.authorization_sha256,
        )
        and cert["original_job_id"] == OLD_JOB
        and cert["recovery_job_id"] == args.recovery_job_id
        and (
            cert["original_completed"],
            cert["new_completed"],
            cert["interrupted_original_attempts"],
        )
        == (86, 170, 1)
        and cert["responses"] == 256
        and cert["unknown"] == 0
        and bundle["independent_audit"]
        == dict(
            path=str((RECOVERY / "INDEPENDENT_AUDIT.json").relative_to(ROOT)),
            sha256=a.digest(a.canonical(cert) + b"\n"),
        ),
        "Final bundle recovery binding differs",
    )
    rows = bundle["rows"]
    ids = [r["request_id"] for r in rows]
    endpoints = bundle["endpoints"]
    require(
        len(ids) == len(set(ids)) == 13760 and a.digest(a.canonical(ids)) == a.FROZEN_IDS_SHA,
        "Final manifest allocation changed",
    )
    require(
        set(endpoints) == {f"{s}/{arm}/{step}" for s in a.SEEDS for arm, step in a.WAVES},
        "Missing/extra MAIN endpoint",
    )
    grouped = {k: [] for k in endpoints}
    for row in rows:
        rid = row["request_id"]
        fields = rid.split("/")
        key = f"{fields[2]}/{fields[3]}/{int(fields[4][1:])}"
        require(
            all(
                re.fullmatch("[0-9a-f]{64}", row[k])
                for k in ("complete_sha256", "native_capture_sha256", "score_sha256")
            ),
            "Missing per-request proof",
        )
        grouped[key].append(row)
    require(len(bundle["waves"]) == 7, "Missing MAIN wave")
    jobs = bundle["scheduler"]
    all_jobs = {}
    counts = {s: 0 for s in a.SEEDS}
    for index, (arm, step) in enumerate(a.WAVES):
        wave = bundle["waves"][index]
        require(set(wave["jobs"]) == {str(s) for s in a.SEEDS}, "Missing or foreign job in wave")
        for field, file in (("pair", "PAIR.json"), ("released", "RELEASE_RESULT.json")):
            ref = wave[field]
            require(
                ref["path"]
                == str((a.RELEASE.parent / f"wave-{index:02d}" / file).relative_to(ROOT))
                and re.fullmatch("[0-9a-f]{64}", ref["sha256"]),
                "Invalid final wave reference",
            )
        for seed in a.SEEDS:
            key = f"{seed}/{arm}/{step}"
            items = grouped[key]
            ep = endpoints[key]
            job = ep["job_id"]
            require(
                wave["jobs"][str(seed)] == job
                and type(job) is int
                and job > 0
                and job not in all_jobs,
                "Wrong or reused endpoint job",
            )
            all_jobs[job] = key
            expected = 1952 if step in (0, 24) else 256
            sid = [r["request_id"] for r in items]
            require(
                len(items) == expected
                and ep["independent_summary"]["metrics"]["assigned"] == expected
                and a.digest(a.canonical(sid))
                == ep["independent_summary"]["evidence"]["request_ids_sha256"],
                "Final per-endpoint order/count differs",
            )
            counts[seed] += expected
            name = f"LH-SATDOSE-MAIN-{seed}-{arm}-s{step:02d}"
            accounting = jobs[str(job)]["rows"]
            raw = "\n".join("|".join(r) for r in accounting)
            if key != KEY:
                a.scheduler_rows(raw, job, name)
                require(all(r["job_id"] == job for r in items), "Row assigned to foreign endpoint")
            else:
                new = ep["recovery_job_id"]
                require(
                    job == OLD_JOB
                    and new == args.recovery_job_id
                    and new not in all_jobs
                    and ep["independent_audit"] == bundle["independent_audit"]
                    and ep["result"] == cert["recovery_result"]
                    and ep["independent_summary"] == cert["independent_summary"]
                    and cert["rows_sha256"]
                    == cert["records"]["sha256"]
                    == a.digest(a.canonical(items) + b"\n")
                    and a.digest(a.canonical(sid)) == cert["ordered_request_ids_sha256"]
                    and all(
                        r["job_id"] == (job if i < INTERRUPTED else new)
                        for i, r in enumerate(items)
                    ),
                    "Original and recovered responses assigned to wrong physical job",
                )
                failed_scheduler_rows(a, raw, name)
                require(
                    jobs[str(job)] == cert["original_accounting"]
                    and jobs[str(new)] == cert["recovery_accounting"],
                    "Actual recovery accounting changed",
                )
                newrows = jobs[str(new)]["rows"]
                a.scheduler_rows("\n".join("|".join(r) for r in newrows), new, RECOVERY_JOB_NAME)
                all_jobs[new] = key
    require(
        len(all_jobs) == 15
        and set(jobs) == {str(j) for j in all_jobs}
        and counts == {s: 6880 for s in a.SEEDS},
        "Scientific lanes and physical job count differ",
    )


def final_receipt(a, data, raw, compressed):
    c = data["recovery"]
    return dict(
        status=FINAL_STATUS,
        responses=13760,
        endpoints=14,
        jobs=15,
        waves=7,
        lanes={"11031": 6880, "11032": 6880},
        original_job_id=OLD_JOB,
        recovery_job_id=c["recovery_job_id"],
        release=c["release"],
        incident=c["incident"],
        authorization=c["authorization"],
        independent_audit=data["independent_audit"],
        auditor_sha256=c["auditor_sha256"],
        content_sha256=a.digest(raw),
        bundle=dict(
            path="FINAL_BUNDLE.json.gz", bytes=len(compressed), sha256=a.digest(compressed)
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--endpoint", action="store_true")
    mode.add_argument("--final", action="store_true")
    mode.add_argument("--verify-directory", type=Path)
    p.add_argument("--release-sha256", required=True)
    p.add_argument("--incident-sha256", required=True)
    p.add_argument("--authorization-sha256", required=True)
    p.add_argument("--recovery-job-id", required=True, type=int)
    args = p.parse_args()
    require(
        all(
            re.fullmatch("[0-9a-f]{64}", s)
            for s in (args.release_sha256, args.incident_sha256, args.authorization_sha256)
        )
        and args.recovery_job_id > 0
        and args.recovery_job_id not in (OLD_JOB, PEER_JOB),
        "Invalid audit arguments",
    )
    a = legacy()
    source_sha = a.digest(a.ordinary(Path(__file__).resolve()).read_bytes())
    if args.verify_directory is not None:
        d = args.verify_directory.resolve(strict=True)
        compressed = a.ordinary(d / "FINAL_BUNDLE.json.gz")
        require(compressed.stat().st_size <= a.MAX_BUNDLE_BYTES, "Oversized compressed MAIN audit")
        blob = compressed.read_bytes()
        with gzip.open(compressed, "rb") as f:
            raw = f.read(a.MAX_BUNDLE_BYTES + 1)
        require(len(raw) <= a.MAX_BUNDLE_BYTES, "Oversized uncompressed MAIN audit")
        data = a.load_json(raw)
        validate_final(a, data, args, source_sha)
        receipt = final_receipt(a, data, raw, blob)
        require(
            a.load_json(a.ordinary(d / "FINAL_RECEIPT.json").read_bytes()) == receipt,
            "Final download receipt mismatch",
        )
        print(json.dumps(receipt, sort_keys=True))
        return
    ctx = context(a, args.release_sha256)
    cert, rows = read_recovery(a, ctx, args)
    if args.endpoint:
        stable_output(a, RECOVERY / "RECOVERED_ROWS.json", a.canonical(rows) + b"\n")
        stable_output(a, RECOVERY / "INDEPENDENT_AUDIT.json", a.canonical(cert) + b"\n")
        print(
            json.dumps(
                dict(status=ENDPOINT_STATUS, receipt=cert["records"], responses=len(rows)),
                sort_keys=True,
            )
        )
        return
    data = merge_final(a, ctx, args, cert, rows)
    validate_final(a, data, args, source_sha)
    raw = a.canonical(data)
    require(len(raw) <= a.MAX_BUNDLE_BYTES, "Oversized final bundle")
    compressed = gzip.compress(raw, mtime=0)
    final = final_receipt(a, data, raw, compressed)
    stable_output(a, RECOVERY / "FINAL_BUNDLE.json.gz", compressed)
    stable_output(a, RECOVERY / "FINAL_RECEIPT.json", a.canonical(final) + b"\n")
    print(json.dumps(final, sort_keys=True))


if __name__ == "__main__":
    main()
