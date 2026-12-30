"""One isolated B update on G4F rollouts, then an exactly matched rescore."""

import importlib.util
import os
import sys
import time
from pathlib import Path
from types import MethodType, SimpleNamespace

import locked
import torch
from mm_core import training as ops
from pilot import CHECKS
from plan import G0, digest, dump, load, need, read, sha, verify, write
from runner import BRIDGE, store

from sr_rule_gemma_pilot import backend, oracle, preflight, step

W = Path.cwd()
BEFORE = W / "pilot"
POST = W / "post"
SRC = W.parent / "sr_rule_gemma_series_20261229/G4F"
KIT = "2602bcbd84edb4d2c5525de690b279c34894a44b9041f53bf985f2c4860e0e3e"
RAW = "80123c350066d211c1afe4c634cd2000a4518c1733668c011187c742a9da8b32"
PIN = "389f9d67959209a514213148907165b959c96d86e797cec2998257a93624ab9f"
UNCHANGED = (
    "group_seed",
    "draw_seed",
    "group_size",
    "group_row_index",
    "seed",
    "seed_semantics",
    "assistant_prefill",
    "prompt_tensor_hash",
    "prompt",
    "model_input",
    "model_snapshot",
    "old_input_id",
    "sampling_parameters",
    "sampling_hash",
    "max_new_tokens",
    "reference_sha256",
)
SMOKE = ("B.DEV.0000", "B.ONLY.0000", "B.M50.01.00")


def post_methods():
    # Only two metadata values depend on whether the sampled policy is g0.
    src = Path(backend.__file__)
    need(sha(src) == BRIDGE["backend.py"], "unregistered backend")
    body = src.read_text()
    for before, after in [
        ("reference_sha256=self.adapter_hash,", 'reference_sha256=self.protocol["adapter"],'),
        ("teacher_is_g0=True,", "teacher_is_g0=False,"),
    ]:
        need(body.count(before) == 1, "metadata patch drift")
        body = body.replace(before, after)
    path = W / "post_backend.py"
    if not path.exists():
        with path.open("x") as f:
            f.write(body)
    need(path.read_text() == body, "unexpected post backend")
    spec = importlib.util.spec_from_file_location("post_backend", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Engine


def inputs():
    need(W.name == "sr_rule_gemma_step_20261230" and preflight.ROOT_DIR == W, "scope")
    done = load(SRC / "done.json")
    lock, targets = verify(W)
    proto = load(BEFORE / "protocol.json")
    frozen = load(BEFORE / "frozen.json")
    need(
        lock == frozen["lock"]
        and lock["kit"] == done["kit"] == KIT
        and done["decision"] == "BILATERAL"
        and done["updates"] == 0
        and sha(BEFORE / "records.jsonl") == done["records"] == RAW
        and frozen["identity"]["g0_sha256"] == G0
        and frozen["identity"]["protocol_sha256"] == preflight.digest(proto) == PIN
        and locked.SEED == proto["seed"] == 2026120711
        and sha(W / "logs/preflight.json")
        == "9709e5e9cb37e64b1890b6bedffcf3666cc6afc8d5f6cf69cf3984d90f7a5e96",
        "wrong baseline",
    )
    need(backend.code_hashes() == proto["code"], "native implementation drift")
    jobs = {}
    meta = {}
    for x in targets:
        k = x["key"]
        batch = x["block"] == "TRAIN"
        jobs[k] = dict(
            **locked.public(x),
            key=k,
            phase="G" if batch else "D0",
            n=8 if batch else 1,
            rng=x["group_seed"] if batch else x["seeds"][0],
        )
        meta[k] = x
    need(len(jobs) == len(targets) == 88 and sum(j["n"] for j in jobs.values()) == 200, "scope")
    parts = [load(BEFORE / "parts" / (k + ".json")) for k in jobs]
    prior = read(BEFORE / "records.jsonl")
    need([x for p in parts for x in p["items"]] == prior and len(prior) == 200, "parts")
    groups = [p for p in parts if jobs[p["key"]]["n"] == 8]
    need([p["key"] for p in groups] == step._keys("B"), "wrong update batch")
    for group, m in zip(groups, read(locked.DATA / "B_M50.jsonl"), strict=True):
        t = meta[group["key"]]
        need(dict(m, prompt=t["prompt"], old_input_id=t["old_input_id"]) == t, "mask drift")
    for key, part in zip(jobs, parts, strict=True):
        need(part["identity"] == frozen["identity"] and key == part["key"], "identity")
        for i, x in enumerate(part["items"]):
            r = x["r"]
            need(
                x["key"] == key
                and x["draw"] == i
                and r["prompt"] == jobs[key]["prompt"]
                and r["policy_sha256"] == r["reference_sha256"] == proto["adapter"]
                and digest(x["s"]) == digest(oracle.score(meta[key], r, i)),
                "prior score or input",
            )
    methods = post_methods()
    plan = dict(
        parent=RAW,
        kit=KIT,
        identity=frozen["identity"],
        seed=locked.SEED,
        task="B",
        arm="M50",
        steps=1,
        train=proto["plan"]["train"],
        optimizer=proto["plan"]["optimizer"],
        post_draws=200,
        formal=False,
        post_backend=sha(W / "post_backend.py"),
        code=sha(W / "CODE.sha256"),
    )
    return SimpleNamespace(**locals())


def ledger(e, d):
    out = []
    for key, j in d.jobs.items():
        file = POST / "parts" / (key + ".json")
        if file.exists():
            part = load(file)
        else:
            public = {a: j[a] for a in ("image", "prompt", "assistant_prefill")}
            t = time.monotonic()
            rows = e.sample(key=key, public=public, n=j["n"], rng=int(j["rng"]))
            items = [
                dict(
                    key=key,
                    draw=i,
                    model=locked.MODEL,
                    g0_sha256=G0,
                    r=r,
                    s=e.score(case=d.meta[key], raw=r, draw=i),
                )
                for i, r in enumerate(rows)
            ]
            part = dict(key=key, identity=e.identity(), seconds=time.monotonic() - t, items=items)
        need(part["identity"] == e.identity() and part["key"] == key, "post identity")
        e.check_trace(key, part)
        if key in SMOKE and key != SMOKE[0]:
            e.smoke(key, e.trace(key))
        store(file, part)
        out.extend(part["items"])
    path = POST / "records.jsonl"
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        write(tmp, out)
        tmp.rename(path)
    need(read(path) == [load_item(x) for x in out], "ledger drift")


def load_item(item):
    import json

    return json.loads(dump(item))


def run(d):
    e = backend.open_g0(out=BEFORE, model=locked.MODEL, seed=locked.SEED)
    start = e.identity()
    need(start == d.frozen["identity"], "g0 drift")
    e.jobs, e.meta = d.jobs, d.meta
    e.regression(read(locked.DATA / "B_scorer_check.jsonl"))
    for p in d.parts:
        e.check_trace(p["key"], p)
    print("Verified all parent traces. Entering single-step transaction.")
    checks = e.fork_one_step(task="B", groups=d.groups)
    need(all(checks[k] is True for k in CHECKS), "step failed")
    receipt = dict(checks=checks)
    e.check_update(task="B", receipt=receipt)
    store(W / "update_B.json", receipt)
    print("Committed", checks)
    state = torch.load(BEFORE / "U_B/state.pt", weights_only=True, map_location="cpu")
    update = load(BEFORE / "U_B/UPDATE.json")
    need(
        ops.state_hash(state) == update["restored_state_sha256"]
        and state["step"] == 1
        and ops.state_hash(state["reference"]) == e.adapter_hash == d.proto["adapter"],
        "reload",
    )
    with step._fork(e.model) as branch:
        with torch.no_grad():
            for k, p in branch.items():
                p.copy_(state["policy"][k])
        e.params = list(branch.values())
        e.versions = [p._version for p in e.params]
        e.adapter_hash = ops.state_hash(ops.trainable_state(e.model))
        need(e.adapter_hash == update["policy_sha256"] != d.proto["adapter"], "policy")
        e.out = POST
        e.traces = POST / "traces"
        e.traces.mkdir(exist_ok=True, parents=True)
        (POST / "parts").mkdir(exist_ok=True)
        e.checked = set()
        proto = dict(
            d.proto,
            parent_protocol=PIN,
            validation=d.plan,
            active_policy=e.adapter_hash,
            kl_reference=d.proto["adapter"],
        )
        store(POST / "protocol.json", proto)
        e.ident = dict(start, policy_sha256=e.adapter_hash, protocol_sha256=preflight.digest(proto))
        e.sample = MethodType(d.methods.sample, e)
        e.smoke = MethodType(d.methods.smoke, e)
        ledger(e, d)
        need(ops.state_hash(ops.trainable_state(e.model)) == e.adapter_hash, "post mutation")
    need(ops.state_hash(ops.trainable_state(e.model)) == d.proto["adapter"], "g0 changed")


def verify_result(d):
    update = load(BEFORE / "U_B/UPDATE.json")
    checks = step._committed(
        SimpleNamespace(identity=lambda: d.frozen["identity"]), "B", d.groups, BEFORE / "U_B"
    )
    receipt = load(W / "update_B.json")["checks"]
    need(
        all(receipt[k] == v for k, v in checks.items()) and all(receipt[k] for k in CHECKS),
        "commit evidence",
    )
    policy = update["policy_sha256"]
    proto = load(POST / "protocol.json")
    need(
        proto
        == dict(
            d.proto,
            parent_protocol=PIN,
            validation=d.plan,
            active_policy=policy,
            kl_reference=d.proto["adapter"],
        ),
        "post protocol",
    )
    identity = dict(
        d.frozen["identity"], policy_sha256=policy, protocol_sha256=preflight.digest(proto)
    )
    rows = read(POST / "records.jsonl")
    need(len(rows) == 200, "incomplete")
    i = 0
    for key, j in d.jobs.items():
        path = POST / "traces" / (key + ".pt")
        need(sha(path) == load(path.with_suffix(".json"))["sha256"], "trace sha")
        trace = torch.load(path, weights_only=True, map_location="cpu")
        need(
            trace["identity"] == identity
            and trace["key"] == key
            and len(trace["rows"]) == j["n"]
            and trace["visual_calls"] > 0
            and trace["processors"] == [],
            "trace",
        )
        for draw, raw in enumerate(trace["rows"]):
            a, b = d.prior[i], rows[i]
            r = b["r"]
            need(
                a["key"] == b["key"] == key
                and a["draw"] == b["draw"] == draw
                and all(a["r"][k] == r[k] for k in UNCHANGED)
                and r["adapter_identity"] == r["policy_sha256"] == policy
                and r["model_identity"] == identity
                and r["protocol_sha256"] == identity["protocol_sha256"]
                and digest(raw) == digest(r)
                and digest(oracle.score(d.meta[key], r, draw)) == digest(b["s"]),
                f"pair drift {key}/{draw}",
            )
            i += 1
    for key in SMOKE:
        smoke = load(POST / f"smoke_{key}.json")
        need(smoke["teacher_is_g0"] is False and smoke["numerics"]["status"] == "FINITE", "smoke")
    done = dict(
        answers=i,
        paired=True,
        updates=1,
        automatic_formal=False,
        policy=policy,
        parent=RAW,
        records=sha(POST / "records.jsonl"),
        commit=checks["commit_sha256"],
        jobs=sorted({x["r"]["job_id"] for x in rows}),
    )
    store(W / "done.json", done)
    print("Verified", done)


if __name__ == "__main__":
    action = sys.argv[1]
    data = inputs()
    if action == "prepare":
        reg = oracle.regression(read(locked.DATA / "B_scorer_check.jsonl"))
        need(reg["passed"] == 182 and reg == load(BEFORE / "regression.json"), "regression")
        audit = W / "mask_audit"
        if not audit.exists():
            audit.mkdir()
            step.audit_masks("B", data.groups, audit)
        need(len(read(audit / "MASKS.jsonl")) == 48, "missing masks")
        store(W / "plan.json", data.plan)
        print("Preflight passed", data.plan)
    else:
        need(load(W / "plan.json") == data.plan and action in ("run", "verify"), "unsealed")
        if action == "run":
            run(data)
        verify_result(data)
