"""Paired zero-update diagnostics. Imports the sealed v3 helpers without running their drivers."""

import os
import shutil
import sys
import time
from pathlib import Path

import cues
from check_ledger import check_rows
from plan import G0, digest, load, need, read, sha, verify, write
from runner import store

W, V2, G3, K3 = [Path(os.environ[k]) for k in ("WORK4", "V2", "G3", "K3")]
SERIES = W.name == "sr_rule_gemma_series_20261229"
STAGE = "G4F" if SERIES else "G4"
G = W / STAGE
K = W / "K4"
L_HASH = "1ed0199dcc471ed71d36962ec294a5c888f0df3432ed6ea0f0f5b658e76653a3"
K_HASH = "3a3358eacc4293958e7456e6a6cc60141026cd8d06cb133cb356daf4e6962d20"


def immutable_rows(path, rows):
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        write(tmp, rows)
        tmp.rename(path)
    check_rows(path, rows)


def g_inputs(action):
    from runner import prepare_env

    lock, old = verify(G3)
    need(lock["kit"] == L_HASH and load(G3 / "done.json")["decision"] == "HOLD", "wrong parent")
    if SERIES:
        import frozen_series
        import series_fix
    targets = []
    for x in old:
        text = (series_fix if SERIES else cues).chart(x["prompt"])
        targets.append(
            dict(
                x,
                prompt=text,
                old_input_id=digest([STAGE, x["old_input_id"], text, x["image_sha256"]]),
            )
        )
    need(len(targets) == 88 and len(set(x["key"] for x in targets)) == 88, "wrong size")
    if SERIES:
        baseline = frozen_series.registered(W, old, targets)
    for c, x in zip(old[:64:2], old[1:64:2], strict=True):
        need(
            c["root_id"] == x["root_id"]
            and cues.chart(c["prompt"]).removesuffix("CHART")
            == cues.chart(x["prompt"]).removesuffix("REPORT"),
            "asymmetry",
        )
    if action == "prepare" and not (G / "lock.json").exists():
        kit = G / "kit"
        # Only edit a fresh copy. Never follow the parent's snapshot link.
        shutil.copytree(G3 / "kit", kit)
        (kit / "targets_private.jsonl").unlink()
        write(kit / "targets_private.jsonl", targets)
        cfg = kit / "config/plan.json"
        spec = load(cfg)
        spec.update(
            stage=STAGE,
            id=STAGE,
            phase="zero_update",
            max_isolated_updates_per_task=0,
            parent_kit=L_HASH,
            experiment=sha(W / "CODE.sha256"),
        )
        spec.pop("future_only", None)
        cfg.unlink()
        store(cfg, spec)
        sums = kit / "SHA256SUMS"
        sums.unlink()
        with sums.open("x") as f:
            for p in sorted(kit.rglob("*")):
                if p.is_file() and p != sums:
                    f.write(f"{sha(p)}  {p.relative_to(kit)}\n")
        store(G / "lock.json", dict(lock, stage=STAGE, kit=sha(sums), updates=0))
    new, actual = verify(G)
    need(actual == targets and new["stage"] == STAGE and new["updates"] == 0, "G4 drift")
    if SERIES:
        need(load(G / "kit/config/plan.json")["experiment"] == sha(W / "CODE.sha256"), "code drift")
    if action != "verify":
        # The native import path only exists after the new kit has been built.
        import importlib

        importlib.invalidate_caches()
        jobs = prepare_env(V2, G, targets)
        need(sum(j["n"] for j in jobs) == 200, "G4 budget")
        if SERIES:
            frozen_series.check_preflight(G, baseline)
        return new, targets, jobs
    if SERIES:
        frozen_series.check_preflight(G, baseline)
    return new, targets, []


def sample_g(lock, targets, jobs):
    import locked

    from sr_rule_gemma_pilot import backend

    out = G / "pilot"
    (out / "parts").mkdir(parents=True, exist_ok=True)
    e = backend.open_g0(out=out, model=locked.MODEL, seed=locked.SEED)
    identity = e.identity()
    need(identity["g0_sha256"] == G0, "g0")
    e.jobs = {j["key"]: j for j in jobs}
    e.meta = {x["key"]: x for x in targets}
    store(out / "frozen.json", dict(identity=identity, lock=lock))
    e.regression(read(locked.DATA / "B_scorer_check.jsonl"))
    rows = []
    for job in jobs:
        key = job["key"]
        path = out / "parts" / (key + ".json")
        need(e.identity() == identity, "policy drift")
        if path.exists():
            part = load(path)
        else:
            public = {a: job[a] for a in ("image", "prompt", "assistant_prefill")}
            start = time.monotonic()
            draws = list(e.sample(public=public, n=job["n"], rng=int(job["rng"]), key=key))
            items = [
                dict(
                    model=locked.MODEL,
                    g0_sha256=G0,
                    key=key,
                    draw=i,
                    r=r,
                    s=e.score(case=e.meta[key], raw=r, draw=i),
                )
                for i, r in enumerate(draws)
            ]
            part = dict(key=key, identity=identity, seconds=time.monotonic() - start, items=items)
        need(part["identity"] == identity and len(part["items"]) == job["n"], "wrong batch")
        e.check_trace(key, part)
        if key in ("B.M50.01.00", "B.ONLY.0000"):
            e.smoke(key, e.trace(key))
        store(path, part)
        rows.extend(part["items"])
    need(e.identity() == identity, "changed g0")
    immutable_rows(out / "records.jsonl", rows)


def g_branch(action):
    import audit
    import compare

    lock, targets, jobs = g_inputs(action)
    if action == "prepare":
        print(STAGE, "frozen", lock)
        return
    from sr_rule_gemma_pilot import oracle
    from sr_rule_gemma_pilot.preflight import digest as protocol_digest

    out = G / "pilot"
    if action == "sample" and not (G / "done.json").exists():
        sample_g(lock, targets, jobs)
    path = out / "records.jsonl"
    proof = load(G / "logs/preflight.json")
    identity = load(out / "frozen.json")["identity"]
    protocol = load(out / "protocol.json")
    need(
        protocol_digest(protocol) == identity["protocol_sha256"]
        and protocol["code"]["kit"] == proof["kit"] == lock["kit"]
        and load(out / "regression.json")["passed"] == 182
        and protocol["seed"] == 2026120711,
        "identity",
    )
    rows = read(path)
    lookup = {(x["key"], x["draw"]): x for x in rows}
    costs = []
    for t in targets:
        key = t["key"]
        part = load(out / "parts" / (key + ".json"))
        trace = out / "traces" / (key + ".pt")
        d = load(trace.with_suffix(".json"))
        need(
            sha(trace) == d["sha256"]
            and d["visual_calls"] > 0
            and not d["processors"]
            and part["identity"] == identity
            and len(part["items"]) == (8 if t["block"] == "TRAIN" else 1),
            "trace",
        )
        for i, x in enumerate(part["items"]):
            raw = x["r"]
            need(
                x == lookup[key, i]
                and digest(x["s"]) == digest(oracle.score(t, raw, i))
                and raw["prompt_tensor_hash"] == proof["inputs"][key]["input_tensor_hash"]
                and raw["protocol_sha256"] == identity["protocol_sha256"]
                and raw["policy_sha256"] == raw["reference_sha256"] == protocol["adapter"],
                "rescore",
            )
        costs.append(dict(key=key, generate_seconds=d["generate_seconds"], peak_GiB=d["peak_GiB"]))
    # Same layout and native gates as L. The gate is descriptive, never an update trigger.
    result = audit.assess("L", targets, rows)
    result.update(stage=STAGE, layout="L", updates=0)
    _, parent = verify(G3)
    previous = read(G3 / "pilot/records.jsonl")
    need(
        sha(G3 / "pilot/records.jsonl")
        == "29e95e6310fda7605f97222a26102732d50e2c2fea99b196fa87df9ec41d3173",
        "wrong L",
    )
    hist, b = compare.view("L", parent, previous)
    current, a = compare.view(STAGE, targets, rows)
    store(
        G / "comparison.json",
        dict(
            conditions=hist + current,
            changes=compare.delta(STAGE, "L", a, b)
            + compare.delta(STAGE + "-ONLY", STAGE, a, a, True),
        ),
    )
    need(
        not any((out / f).exists() for f in ("ADAM_B.json", "update_B.json", "U_B")),
        "unexpected update",
    )
    store(G / "audit.json", result)
    store(G / "costs.json", costs)
    store(
        G / "done.json",
        dict(
            answers=len(rows),
            decision=result["signal"],
            updates=0,
            automatic_formal=False,
            kit=lock["kit"],
            records=sha(path),
            audit=sha(G / "audit.json"),
        ),
    )
    print(STAGE, "verified", load(G / "done.json"))


def k_branch(action):
    import kpilot as kp
    from k_readout import receipt

    k = kp.get_tool(V2)
    original = K3 / "signal_plan"
    need(sha(original / "manifest.json") == K_HASH, "K3 panel changed")
    meta = k.verify(original, "pilot")
    need(
        meta["k3"] == sha(K3 / "base/manifest.json")
        and sha(K3 / "k3_summary.json")
        == "f84986f4d94e7eda534422dd7306385f3e3ade171ec5c62aa3d024e10d120d45",
        "K3 seal",
    )
    requests = {}
    for name, stage, file in [("pairs", "pilotPair", "pairs"), ("groups", "pilot", "requests")]:
        src = read(original / (file + ".jsonl"))
        jobs = [dict(x, prompt=cues.knowledge(x["prompt"])) for x in src]
        for a, b in zip(jobs[::2], jobs[1::2], strict=True):
            if name == "groups":
                need(
                    a["prompt"].removesuffix("PASSAGE") == b["prompt"].removesuffix("MEMORY"),
                    "K asymmetry",
                )
        need(
            len(jobs) == (64 if name == "pairs" else 16)
            and all(j["rng"] == k.stream(j["key"]) for j in jobs),
            "K panel",
        )
        requests[name] = (stage, jobs)
    manifest = dict(
        stage="K4",
        parent=K_HASH,
        cb_reused=256,
        updates=0,
        answers=192,
        experiment=sha(W / "CODE.sha256"),
        prompts={n: {j["key"]: k.h(j) for j in jobs} for n, (_, jobs) in requests.items()},
    )
    if action == "prepare":
        (K / "base").mkdir(exist_ok=True, parents=True)
        store(K / "base/manifest.json", manifest)
        print("K4 frozen", k.h(manifest))
        return
    need(load(K / "base/manifest.json") == manifest, "K4 lock")
    if action == "sample" and not (K / "done.json").exists():
        job = os.environ["SLURM_JOB_ID"]
        backend = kp.module(V2 / "sr_rule_generalization/k_backend.py", kp.ENGINE)
        need(job.isdecimal() and backend.torch.cuda.device_count() == 1, "one GPU")
        folder = K / "run"
        folder.mkdir(exist_ok=True)
        sampler = backend.Sampler(V2, folder, k, job, K / "base")
        for name, (stage, jobs) in requests.items():
            for sub in ("traces", "replay"):
                (folder / name / sub).mkdir(parents=True, exist_ok=True)
            backend.execute(k, sampler, folder / name, job, stage, jobs, K / (name + ".jsonl"))
    check = kp.verify_cb(k, K)
    costs = []
    for name, (stage, jobs) in requests.items():
        check(name, stage, jobs, K / (name + ".jsonl"))
        costs.extend(receipt(K, name, j["key"]) for j in jobs)
    # diagnostics reads original IDs, accepted strings, mask order and closed-book counts.
    # Changed public prompts were already authenticated with verify_cb against the v4 seal.
    result, panel, masks = k.diagnostics(original, K / "pairs.jsonl", K / "groups.jsonl")
    mixed = dict(focus_D=0, ccf_D=0, ccf_K=0)
    for a in masks:
        if a["policy_keep"] and a["variant"] == "D":
            key = a["arm"].removeprefix("pilot_mask_") + "_" + a["side"]
            mixed[key] += int(0 < sum(a["J"]) < 8)
    if min(mixed.values()) < 1:
        result["flags"].append("MASK_REVIEW")
    result.update(
        stage="K4",
        answers=192,
        updates=0,
        automatic_launch=False,
        hypothetical_mixed_D=mixed,
        decision="HOLD" if result["flags"] else "REVIEW_SIGNAL_ONLY",
        seal=sha(K / "base/manifest.json"),
    )
    immutable_rows(K / "panel_scores.jsonl", panel)
    immutable_rows(K / "hypothetical_masks.jsonl", masks)
    store(K / "costs.json", costs)
    store(K / "done.json", result)
    print("K4 verified", result["groups"], result["decision"], mixed)


if __name__ == "__main__":
    branch, action = sys.argv[1:]
    need(
        action in ("prepare", "sample", "verify")
        and Path.cwd() == W
        and (W.name == "sr_rule_prompt_dev_v4_20261229" or (SERIES and branch == "G4F")),
        "scope",
    )
    {STAGE: g_branch, "K4": k_branch}[branch](action)
