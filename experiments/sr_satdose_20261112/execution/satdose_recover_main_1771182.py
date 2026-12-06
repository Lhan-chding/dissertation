"""Resume only the stranded 11032/T1/16 endpoint in a fresh evidence directory.

The original 86 captures and the unscorable original attempt at request 87 stay
in place. One explicitly authorized retry of 87 and the 169 never-started
requests run through the original native evaluation runtime and GenerationBridge.
The result links both physical ledgers. An independent audit must accept the join.
"""

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path("/projects/_ssd/varunssd/louis-ssvc/sr_satdose_20261112/prepared_data_v1")
BASE = ROOT / "execution_releases/main_recovery_1771182_v1"
OLD = ROOT / "main_control/start-11032/T1/step-016"
PEER = ROOT / "main_control/start-11031/T1/step-016"
PARALLEL = ROOT / "external_parallel_main_v1/execution/parallel_main_control.py"
PARALLEL_SHA = "6d0dddbaff5eb88aa72027e54ca00bb9535904b71a0791fe12bd39cae0d4e375"
FAILED = 1771182
PEER_JOB = 1771181
JOB_NAME = "LH-SATDOSE-MAIN-11032-T1-s16-R1"
SELECTION = {"start_seed": 11032, "arm": "T1", "step": 16}
PREFIX = 86
TOTAL = 256
WAVE = 5


def require(value, message):
    if not value:
        raise ValueError("HOLD_MAIN_RECOVERY: " + message)


def simple_ref(ref):
    return {"path": ref["path"], "sha256": ref["sha256"]}


def digest(path):
    require(
        path.is_absolute() and path.resolve(strict=True) == path and path.is_file(),
        "Noncanonical source",
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bootstrap(admission_path, sha):
    require(
        admission_path == BASE / "ADMISSION.json" and digest(admission_path) == sha,
        "Admission differs",
    )
    require(digest(PARALLEL) == PARALLEL_SHA, "Original parallel source differs")
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("satdose_recovery_original_parallel", PARALLEL)
    parallel = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = parallel
    spec.loader.exec_module(parallel)
    admission = json.loads(admission_path.read_bytes())
    release_path = parallel.release_directory() / "RELEASE.json"
    require(
        admission["release"]["path"] == str(release_path.relative_to(ROOT)), "Wrong MAIN release"
    )
    m, release, terminal, coverage = parallel.bootstrap(
        release_path, admission["release"]["sha256"]
    )
    require(
        m.read(admission_path) == admission and m.ref(release_path) == admission["release"],
        "Admission or release changed",
    )
    require(
        admission["schema"] == "sr-satdose-main-recovery-1771182-v1"
        and admission["failed_job"] == FAILED
        and admission["selection"] == SELECTION,
        "Wrong recovery scope",
    )
    require(
        m.bound(admission["controller"])
        == Path(__file__).resolve(strict=True)
        == BASE / "satdose_recover_main_1771182.py",
        "Controller not bound to this recovery",
    )
    require(
        m.bound(admission["incident"]) == BASE / "INCIDENT.json"
        and m.bound(admission["authorization"]) == BASE / "AUTHORIZATION.json",
        "Wrong incident or authorization path",
    )
    return parallel, m, release, terminal, coverage, admission


def verify_prefix(manifest, entries, authorization):
    ids = [row["request_id"] for row in manifest]
    require(len(ids) == len(set(ids)) == TOTAL and len(entries) == TOTAL, "Wrong frozen population")
    for ordinal, (row, entry) in enumerate(zip(manifest, entries, strict=True), 1):
        require(
            (entry["ordinal_1based"], entry["request_id"], entry["seed"])
            == (ordinal, row["request_id"], row["seed"]),
            "Foreign/reordered recovery request",
        )
        expected = (
            {"BEGIN", "CAPTURE", "COMPLETE"}
            if ordinal <= PREFIX
            else {"BEGIN"}
            if ordinal == PREFIX + 1
            else set()
        )
        require(set(entry["records"]) == expected, "Partial evidence boundary changed")
        for kind, ref in entry["records"].items():
            stem = hashlib.sha256(row["request_id"].encode()).hexdigest()
            require(
                ref["path"] == str((OLD / "endpoint" / f"{stem}.{kind}.json").relative_to(ROOT)),
                "Attempt is not at its frozen path",
            )
    require(
        authorization.get("failed_job") == FAILED
        and authorization.get("retry_interrupted_request") is True
        and authorization.get("request_id") == ids[PREFIX],
        "One named interrupted retry needs explicit authorization",
    )
    return ids


def verify_original_files(m, incident):
    expected = incident["original_files"]
    files = {}
    for path in OLD.rglob("*"):
        require(
            path.resolve(strict=True) == path and (path.is_dir() or path.is_file()),
            "Noncanonical original evidence",
        )
        if path.is_file():
            files[str(path.relative_to(OLD))] = path
    require(set(files) == set(expected), "Original incident inventory changed")
    for name, path in files.items():
        reference = expected[name]
        require(
            m.bound(simple_ref(reference)) == path and path.stat().st_size == reference["bytes"],
            "Original evidence changed: " + name,
        )


def check_scheduler():
    result = subprocess.run(
        [
            "sacct",
            "-X",
            "-nP",
            "-j",
            f"{FAILED},{PEER_JOB}",
            "-o",
            "JobIDRaw,JobName%80,State%50,ExitCode",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    rows = [row.split("|") for row in result.stdout.splitlines() if row.strip()]
    require(
        sorted(rows)
        == sorted(
            [
                [str(PEER_JOB), "LH-SATDOSE-MAIN-11031-T1-s16", "COMPLETED", "0:0"],
                [str(FAILED), "LH-SATDOSE-MAIN-11032-T1-s16", "FAILED", "0:15"],
            ]
        ),
        "Original failed and completed jobs are not independently confirmed",
    )


def model_endpoint(selection, policy_sha, reference_sha):
    # Native evaluation identities include the experiment ID. Scope selects the request set.
    return {k: v for k, v in selection.items() if k != "scope"} | dict(
        policy_sha256=policy_sha, reference_sha256=reference_sha
    )


def prepare(admission_path, sha):
    p, m, release, terminal, coverage, admission = bootstrap(admission_path, sha)
    m._hold_free()
    p.wave_healthy(WAVE)
    check_scheduler()
    slots = m._existing_slots()
    require(
        set(slots) == p.endpoint_keys(p.WAVES[: WAVE + 1]), "Unexpected committed/active endpoints"
    )
    pair_ref = m.ref(p.wave_directory(WAVE) / "PAIR.json")
    released_ref = m.ref(p.wave_directory(WAVE) / "RELEASE_RESULT.json")
    pair = m.read(m.bound(pair_ref))
    released = m.read(m.bound(released_ref))
    p.validate_pair(pair, admission["release"], WAVE, 11032, str(FAILED))
    p.validate_released(released, pair, pair_ref)
    p.verify_scheduler_publication(m, pair, released)
    require(pair["jobs"] == {"11031": PEER_JOB, "11032": FAILED}, "Wrong original pair")
    incident = m.read(m.bound(admission["incident"]))
    require(
        incident["job_id"] == FAILED and incident["endpoint"] == SELECTION,
        "Wrong cancellation incident",
    )
    verify_original_files(m, incident)
    original_binding = simple_ref(incident["failed_binding"])
    require(
        m.bound(original_binding) == OLD / "ENDPOINT_BINDING.json"
        and m.bound(simple_ref(incident["failed_claim"])) == OLD / "CLAIM.json"
        and m.bound(simple_ref(incident["peer_result"])) == PEER / "RESULT.json",
        "Foreign incident binding",
    )
    peer = m.read(PEER / "RESULT.json")
    require(
        peer["responses"] == TOTAL
        and peer["job_id"] == PEER_JOB
        and peer["status"] == "MAIN_ENDPOINT_COMPLETE"
        and peer["release"] == admission["release"],
        "Completed peer does not match the frozen release",
    )
    binding = m.read(OLD / "ENDPOINT_BINDING.json")
    claim = m.read(OLD / "CLAIM.json")
    require(
        claim["job_id"] == FAILED
        and claim["release"] == admission["release"]
        and claim["pair"] == pair_ref
        and claim["released"] == released_ref,
        "Original failed claim differs",
    )
    freeze = m.read(ROOT / "DESIGN_FREEZE.json")
    require(m.sha(ROOT / "DESIGN_FREEZE.json") == m.FREEZE_SHA, "Freeze differs")

    def artifact(key):
        return m.bound(freeze["artifacts"][key])

    registry = m.backend.FrozenRegistry(
        artifact("config"),
        ROOT,
        ROOT / "DESIGN_FREEZE.json",
        [
            artifact(k)
            for k in (
                "train_manifest",
                "dry_manifest",
                "dev_manifest",
                "prefix_calib_manifest",
                "main_manifest",
            )
        ],
        artifact("inputs"),
        artifact("images"),
    )
    manifest_path = artifact("main_manifest")
    require(
        m.bound(simple_ref(incident["frozen_manifest"])) == manifest_path
        and coverage.build_plan(manifest_path) == m.read(m.bound(release["plan"])),
        "Original MAIN plan differs",
    )
    rows = m.tx.rows(manifest_path)
    m.evaluation.validate_manifest(rows, "MAIN")
    manifest = [row for row in rows if all(row[k] == v for k, v in SELECTION.items())]
    selection, requests = m.runtime._selection(registry, 11032, "T1", 16, "MAIN")
    ids = verify_prefix(manifest, incident["requests"], m.read(m.bound(admission["authorization"])))
    require(
        ids == [r["request_id"] for r in requests]
        and m.backend.object_sha(ids) == binding["request_ids_sha256"],
        "Registry request ordering differs",
    )
    raw_rows = m.tx.rows(OLD / "endpoint/RAW.jsonl")
    require(
        [r["request_id"] for r in raw_rows] == ids[:PREFIX], "Raw input not an exact frozen prefix"
    )
    for row, entry in zip(raw_rows, incident["requests"][:PREFIX], strict=True):
        for reference in entry["records"].values():
            require(
                incident["original_files"][str((ROOT / reference["path"]).relative_to(OLD))]
                == reference,
                "Request records and incident inventory differ",
            )
        completed = m.read(m.bound(simple_ref(entry["records"]["COMPLETE"])))
        require(
            all(row[k] == v for k, v in completed.items()), "Prefix raw differs from its complete"
        )
    begun = m.read(m.bound(simple_ref(incident["requests"][PREFIX]["records"]["BEGIN"])))
    require(
        begun
        == dict(
            request_id=ids[PREFIX],
            seed=requests[PREFIX]["seed"],
            endpoint=binding["endpoint"],
            design_freeze_sha256=m.FREEZE_SHA,
            status="ATTEMPTED_UNKNOWN",
        ),
        "Interrupted request differs",
    )
    old_events = m.tx.rows(OLD / "endpoint/accounting.jsonl")
    require(
        len(old_events) == 2 * PREFIX + 1
        and old_events[-1]["kind"] == "completion_attempts"
        and old_events[-1]["count"] == 1
        and old_events[-1]["metadata"]["group_seed"] == requests[PREFIX]["seed"],
        "Interrupted request accounting differs",
    )
    prior, previous, processes = p.previous_endpoints(
        m, admission["release"], terminal, registry, WAVE, slots
    )
    require(previous == pair["previous_results"], "Original prerequisite endpoints differ")
    process = m._process()
    require(
        process not in [*processes, claim["process_identity"], peer["process_identity"]],
        "Reused worker process",
    )
    source = registry.config["start_bindings"]["11032"]
    commit = terminal.audit_spec["trusted_commits"]["11032/T1"][15]
    marker = m.read(m.bound(commit))
    identity = marker["identity"]
    require(
        identity["train_seed"] == 11032
        and identity["arm"] == "T1"
        and identity["execution_sources_sha256"]
        == m.backend.object_sha(terminal.original["execution_sources"]),
        "Different training policy identity",
    )
    lock = m.read(artifact("source_lock"))
    native = m.fork_loader.load_native_ops(lock["native_src"], lock["native_files"])
    store = m.tx.TransactionStore(
        ROOT,
        ROOT / "DESIGN_FREEZE.json",
        m.FREEZE_SHA,
        identity,
        native=native,
        genesis_reference=marker["transaction"]["genesis_reference"],
    )
    with p.file_mutex(m.bound(admission["release"])):
        require(store.inspect_committed(16, commit["sha256"]) == marker, "Checkpoint differs")
    checkpoint = dict(commit=commit, state=m.ref(store.path / "step-016/state.pt"))
    endpoint = model_endpoint(selection, marker["policy_sha256"], source["reference_sha256"])
    require(checkpoint == binding["checkpoint"], "Wrong original checkpoint")
    require(endpoint == binding["endpoint"], "Wrong original endpoint")
    modules = dict(
        evaluation_runtime=m.runtime,
        evaluation_loader=m.runtime.loader,
        training_state=m.runtime.state,
        training_transaction=m.tx,
    )
    sources = {}
    for name, module in modules.items():
        file = Path(module.__file__).resolve()
        require(
            m.sha(file) == terminal.original["sources"][str(file.relative_to(terminal.package))],
            "Source differs",
        )
        sources[name] = dict(path=str(file), sha256=m.sha(file))
    original_sources = dict(sources, authority=dict(path=str(PARALLEL), sha256=PARALLEL_SHA))
    require(
        m.backend.object_sha(original_sources) == binding["execution_sources_sha256"],
        "Original authority differs",
    )
    sources["authority"] = dict(
        path=str(Path(__file__).resolve(strict=True)), sha256=admission["controller"]["sha256"]
    )
    require(
        m.storage._budget(release["storage_budget"], m.storage._now())["scope"] == "MAIN_ONLY",
        "Wrong storage budget",
    )
    terminal.stable()
    prior.stable()
    return dict(
        m=m,
        parallel=p,
        terminal=terminal,
        prior=prior,
        release=release,
        admission=admission,
        incident=incident,
        admission_ref=m.ref(admission_path),
        original_binding=original_binding,
        pair_ref=pair_ref,
        released_ref=released_ref,
        peer_ref=simple_ref(incident["peer_result"]),
        freeze=freeze,
        manifest=manifest,
        requests=requests,
        registry=registry,
        selection=selection,
        ids=ids,
        endpoint=endpoint,
        process=process,
        store=store,
        identity=identity,
        commit=commit,
        checkpoint=checkpoint,
        sources=sources,
        sources_sha=m.backend.object_sha(sources),
        frozen_binding=binding,
    )


def authority_for(ctx, lease, claim_ref, submit_ref, output):
    m = ctx["m"]

    class RecoveryAuthority(m.runtime.AuthenticatedEvaluationAuthority):
        def __init__(self):
            self.index = PREFIX
            super().__init__(ctx["sources"]["authority"])

        def fast(self):
            lease.active()
            require(m._process() == ctx["process"], "Worker identity changed")
            m._hold_free()
            ctx["parallel"].wave_healthy(WAVE)
            for ref in (
                claim_ref,
                submit_ref,
                ctx["admission_ref"],
                ctx["pair_ref"],
                ctx["released_ref"],
                ctx["peer_ref"],
                ctx["original_binding"],
                ctx["terminal"].receipt,
                *[
                    ctx["admission"][k]
                    for k in ("release", "incident", "authorization", "controller")
                ],
            ):
                m.bound(ref)
            for key in (
                "original_train_release",
                "terminal_spec",
                "terminal_publication",
                "terminal_manifest",
                "terminal_admission",
                "storage_budget",
                "plan",
            ):
                m.bound(ctx["release"][key])
            for base, files in (
                (Path(ctx["release"]["parallel_root"]), ctx["release"]["parallel_sources"]),
                (Path(ctx["release"]["external_root"]), ctx["release"]["external_sources"]),
                (ctx["terminal"].package, ctx["terminal"].original["sources"]),
            ):
                for name, value in files.items():
                    require(m.sha(base / name) == value, "Bound MAIN source changed")
            require(
                set(m._existing_slots())
                == ctx["parallel"].endpoint_keys(ctx["parallel"].WAVES[: WAVE + 1])
                and not (BASE / "run/HOLD.json").exists(),
                "Endpoint or technical status changed",
            )

        def boundary(self):
            self.fast()
            require(self.index in (PREFIX, TOTAL), "Partial recovery boundary")
            ctx["terminal"].stable()
            ctx["prior"].stable()
            verify_original_files(m, ctx["incident"])
            m._capture_inventory(output, ctx["ids"][PREFIX : self.index])
            with ctx["parallel"].file_mutex(m.bound(ctx["admission"]["release"])):
                ctx["store"].inspect_committed(16, ctx["commit"]["sha256"])

        def verify(
            self,
            *,
            root,
            selection,
            endpoint,
            design_freeze_sha256,
            execution_sources_sha256,
            request_ids_sha256,
            request_id,
        ):
            self.fast()
            require(
                root == ROOT
                and selection == ctx["selection"]
                and endpoint == ctx["endpoint"]
                and design_freeze_sha256 == m.FREEZE_SHA
                and execution_sources_sha256 == ctx["sources_sha"]
                and request_ids_sha256 == m.backend.object_sha(ctx["ids"]),
                "Runtime recovery identity differs",
            )
            spec = m.read(m.bound(ctx["terminal"].audit_spec["admission_spec"]))
            result = dict(
                schema="sr-satdose-authenticated-evaluation-authority-v1",
                selection=selection,
                endpoint=endpoint,
                design_freeze_sha256=m.FREEZE_SHA,
                config_sha256=m.CONFIG_SHA,
                execution_sources_sha256=execution_sources_sha256,
                request_ids_sha256=request_ids_sha256,
                request_id=request_id,
                admission=ctx["terminal"].audit_spec["admission"],
                registration=spec["documents"]["registration"],
                gpu_report=spec["documents"]["gpu_report"],
                terminal=ctx["terminal"].receipt,
            )
            if request_id is not None:
                require(
                    self.index < TOTAL and ctx["ids"][self.index] == request_id,
                    "Repeated or reordered recovery draw",
                )
                if self.index > PREFIX:
                    prev = hashlib.sha256(ctx["ids"][self.index - 1].encode()).hexdigest()
                    require(
                        (output / (prev + ".COMPLETE.json")).is_file(),
                        "Previous recovery draw incomplete",
                    )
                stem = hashlib.sha256(request_id.encode()).hexdigest()
                begin = output / (stem + ".BEGIN.json")
                require(
                    m.read(begin)
                    == dict(
                        request_id=request_id,
                        seed=ctx["requests"][self.index]["seed"],
                        endpoint=endpoint,
                        design_freeze_sha256=m.FREEZE_SHA,
                        status="ATTEMPTED_UNKNOWN",
                    ),
                    "New BEGIN differs from registered request",
                )
                result["begin"] = m.ref(begin)
                self.index += 1
            return result

    return RecoveryAuthority()


def execute(ctx):
    p, m = ctx["parallel"], ctx["m"]
    directory = BASE / "run"
    output = directory / "endpoint"
    submission = m.read(BASE / "RELEASE.json")
    submit_ref = m.ref(BASE / "RELEASE.json")
    allocation = m.first_two._allocation()
    require(
        type(submission["job_id"]) is int
        and str(submission["job_id"]) == allocation["job_id"]
        and submission["job_id"] not in (FAILED, PEER_JOB)
        and submission["job_name"] == allocation["observation"]["JobName"] == JOB_NAME
        and submission["admission"] == ctx["admission_ref"],
        "Unverified recovery Slurm job",
    )
    with p.LaneLease(11032) as lease:
        # Recheck under the actual exclusive lane lease. A second attempt may
        # not reuse, relocate or clear any already claimed recovery evidence.
        verify_original_files(m, ctx["incident"])
        m._hold_free()
        directory.mkdir()
        m.tx.fsync_directory(directory.parent)
        output.mkdir()
        m.tx.fsync_directory(directory)
        claim = dict(
            schema="sr-satdose-main-recovery-claim-v1",
            job_id=submission["job_id"],
            original_job_id=FAILED,
            selection=SELECTION,
            process_identity=ctx["process"],
            release=ctx["admission"]["release"],
            recovery_admission=ctx["admission_ref"],
            recovery_submission=submit_ref,
            output=str(output),
            preserved=PREFIX,
            remaining=TOTAL - PREFIX,
            interrupted_request_id=ctx["ids"][PREFIX],
        )
        m.tx.write_once(directory / "CLAIM.json", claim)
        auth = authority_for(ctx, lease, m.ref(directory / "CLAIM.json"), submit_ref, output)
        handle = None
        try:
            m.tx.write_once(
                directory / "STORAGE.json",
                m.storage_check(output, ctx["release"]["storage_budget"]),
            )
            auth.boundary()
            binding = dict(ctx["frozen_binding"], execution_sources_sha256=ctx["sources_sha"])
            m.tx.write_once(directory / "ENDPOINT_BINDING.json", binding)
            with p.file_mutex(m.bound(ctx["admission"]["release"])):
                handle = m.runtime.build_evaluation_runtime(
                    ctx["registry"],
                    m.bound(ctx["freeze"]["artifacts"]["source_lock"]),
                    start_seed=11032,
                    arm="T1",
                    step=16,
                    scope="MAIN",
                    output_dir=output,
                    authority=auth,
                    authority_source_reference=ctx["sources"]["authority"],
                    execution_sources=ctx["sources"],
                    expected_execution_sources_sha256=ctx["sources_sha"],
                    commit_store=ctx["store"],
                    expected_identity=ctx["identity"],
                    expected_commit_sha256=ctx["commit"]["sha256"],
                )
            require(handle.endpoint() == ctx["endpoint"], "Loaded recovery endpoint differs")
            bridge = m.backend.GenerationBridge(ctx["registry"], output, handle, handle.endpoint)
            complete = [
                simple_ref(row["records"]["COMPLETE"])
                for row in ctx["incident"]["requests"][:PREFIX]
            ]
            raw_path = output / "RAW.jsonl"
            fd = os.open(raw_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, "wb") as raw:
                for manifest in ctx["manifest"][PREFIX:]:
                    rid = manifest["request_id"]
                    original = bridge.generate_one(
                        rid, terminal=m.read(m.bound(ctx["terminal"].receipt))
                    )
                    row = dict(
                        original,
                        **{k: v for k, v in manifest.items() if k != "request_id"},
                        scope="MAIN",
                        suffix_text=original["generated_text"],
                    )
                    raw.write(m.tx.canonical(row) + b"\n")
                    raw.flush()
                    os.fsync(raw.fileno())
                    complete.append(
                        m.ref(
                            output / (hashlib.sha256(rid.encode()).hexdigest() + ".COMPLETE.json")
                        )
                    )
            after = handle.endpoint()
            closed = handle.close()
            handle = None
            require(
                after == ctx["endpoint"]
                and closed["attempted_requests"] == TOTAL - PREFIX
                and all(
                    closed[k] == 0
                    for k in ("optimizer_steps", "scheduler_steps", "parameter_updates")
                ),
                "Wrong recovery draw count or changed model",
            )
            auth.boundary()
            events = m.tx.rows(output / "accounting.jsonl")
            require(len(events) == 2 * (TOTAL - PREFIX), "Recovery accounting length differs")
            for i, row in enumerate(ctx["manifest"][PREFIX:]):
                generated = m.read(m.bound(complete[PREFIX + i]))
                for event, kind, count in zip(
                    events[2 * i : 2 * i + 2],
                    ("completion_attempts", "generated_tokens"),
                    (1, len(generated["tokens"])),
                    strict=True,
                ):
                    require(
                        event["kind"] == kind
                        and event["count"] == count
                        and event["metadata"]["group_seed"] == row["seed"],
                        "Recovery native costs differ",
                    )
            m.tx.write_once(directory / "CLOSE.json", closed)
            inc = ctx["incident"]
            receipt = dict(
                schema="sr-satdose-main-recovery-completion-v1",
                status="RECOVERED_ENDPOINT_CAPTURE_COMPLETE",
                scope="MAIN",
                responses=TOTAL,
                suffix_responses=TOTAL - PREFIX,
                endpoint_binding_sha256=m.sha(directory / "ENDPOINT_BINDING.json"),
                endpoint_before=ctx["endpoint"],
                endpoint_after=after,
                complete_files=complete,
                raw_parts=[simple_ref(inc["raw"]), m.ref(raw_path)],
                accounting_parts=[
                    simple_ref(inc["accounting"]),
                    m.ref(output / "accounting.jsonl"),
                ],
                original_binding=ctx["original_binding"],
                interrupted_begin=simple_ref(inc["requests"][PREFIX]["records"]["BEGIN"]),
                recovery_admission=ctx["admission_ref"],
                incident=ctx["admission"]["incident"],
                authorization=ctx["admission"]["authorization"],
                optimizer_created=False,
                scheduler_created=False,
                optimizer_steps=0,
                scheduler_steps=0,
                parameter_updates=0,
                extra_forward_sequences=0,
            )
            m.tx.write_once(output / "RECEIPT.json", receipt)
            result = dict(
                schema="sr-satdose-main-recovery-result-v1",
                status="MAIN_ENDPOINT_RECOVERY_COMPLETE",
                **SELECTION,
                responses=TOTAL,
                job_id=submission["job_id"],
                original_job_id=FAILED,
                release=ctx["admission"]["release"],
                recovery_admission=ctx["admission_ref"],
                terminal=ctx["terminal"].receipt,
                checkpoint=ctx["checkpoint"],
                process_identity=ctx["process"],
                design_freeze_sha256=m.FREEZE_SHA,
                receipt=m.ref(output / "RECEIPT.json"),
                endpoint_binding=m.ref(directory / "ENDPOINT_BINDING.json"),
                close=m.ref(directory / "CLOSE.json"),
            )
            m.tx.write_once(directory / "RESULT.json", result)
        except BaseException as exc:
            # Keep the native exception even if closing a poisoned runtime fails.
            if handle is not None:
                with contextlib.suppress(Exception):
                    handle.close()
            m.tx.write_once(
                directory / "HOLD.json",
                dict(
                    status="HOLD_MAIN_RECOVERY",
                    error_type=type(exc).__name__,
                    error=str(exc),
                    current_request_count=auth.index - PREFIX,
                ),
            )
            raise
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--admission-sha256", required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    ctx = prepare(args.admission, args.admission_sha256)
    if args.execute:
        result = execute(ctx)
    else:
        require(not os.path.lexists(BASE / "run"), "A recovery run already exists")
        result = dict(
            status="RECOVERY_CPU_PREFLIGHT_COMPLETE",
            selection=SELECTION,
            responses=TOTAL,
            preserved=PREFIX,
            recovery_requests=TOTAL - PREFIX,
            interrupted_request_id=ctx["ids"][PREFIX],
        )
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
