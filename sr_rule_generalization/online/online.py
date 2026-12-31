"""Two independent eight-step online trajectories, one per GPU."""

import sys
import time
from pathlib import Path

import locked
import torch
from half import evaluate
from plan import digest, load, read, sha
from replay import probe, tests
from runner import store
from views import mixed_ids, near

from sr_rule_gemma_pilot import oracle, preflight
from sr_rule_generalization.formal import driver, optimize
from sr_rule_generalization.formal.schedule import SAMPLING, need

ROOT = Path.cwd()
B = ROOT.parent / "sr_rule_gemma_b24_20261230"
NATIVE_ROWS = optimize._rows


def attach_views(engine):
    # The original runtime supplies one repeated prefix to generate. Replace
    # alternate rows before generation, verify returned prefixes before logging.
    engine.views = {}
    generate, native = engine.model.generate, engine.kernel

    def emit(*args, **kwargs):
        key = engine.job_spec["key"]
        if key not in engine.views:
            need(engine.job_spec["n"] == 1, "unregistered G8")
            return generate(*args, **kwargs)
        ids = kwargs["input_ids"]
        mixed = mixed_ids(ids, engine.views[key][0].to(ids.device))
        kwargs["input_ids"] = mixed
        result = generate(*args, **kwargs)
        need(torch.equal(result.sequences[:, : mixed.shape[1]], mixed), "generated prefix")
        return result

    def kernel(*args, **kwargs):
        key = engine.job_spec["key"]
        if key in engine.views:
            _, routing, prompt = engine.views[key]
            callback = kwargs["on_completion"]

            def record(r):
                r["view"] = r["group_row_index"] % 2
                if r["view"]:
                    r.update(
                        prompt=prompt,
                        model_input=dict(r["model_input"], prompt=prompt),
                        prompt_tensor_hash=routing["input_tensor_hash"],
                        input_routing=routing,
                        image_routing=routing,
                    )
                callback(r)

            kwargs["on_completion"] = record
        return native(*args, **kwargs)

    engine.model.generate = emit
    engine.kernel = kernel


def train_group(e, k):
    t, j = e.meta[k], e.jobs[k]
    public = {f: j[f] for f in ("image", "prompt", "assistant_prefill")}
    prompt = near(public["prompt"])
    alt, routing = preflight.encode(e.processor, dict(public, prompt=prompt))
    e.views[k] = alt["input_ids"], routing, prompt
    path = e.out / "parts" / (k + ".json")
    if path.exists():
        part = load(path)
    else:
        start = time.monotonic()
        ans = e.sample(key=k, public=public, n=8, rng=int(j["rng"]))
        items = [
            dict(
                key=k,
                draw=i,
                model=locked.MODEL,
                g0_sha256=e.g0,
                r=r,
                s=e.score(case=t, raw=r, draw=i),
            )
            for i, r in enumerate(ans)
        ]
        part = dict(key=k, identity=e.identity(), seconds=time.monotonic() - start, items=items)
    tr = e.trace(k)
    original = tr["inputs"]
    hashes = [e.proof["inputs"][k]["input_tensor_hash"], routing["input_tensor_hash"]]
    need(
        part["identity"] == e.identity()
        and part["key"] == k
        and len(part["items"]) == 8
        and tr["visual_calls"] > 0
        and tr["processors"] == []
        and preflight.tensor_hash(original) == hashes[0]
        and all(torch.equal(original[f], alt[f]) for f in original if f != "input_ids"),
        "view identity",
    )
    for i, x in enumerate(part["items"]):
        r = x["r"]
        need(
            x["key"] == k
            and x["draw"] == i
            and r["view"] == i % 2
            and digest(r) == digest(tr["rows"][i])
            and r["model_input"]["prompt"] == r["prompt"] == (prompt if i % 2 else j["prompt"])
            and r["model_input"]["image_sha256"] == t["image_sha256"]
            and r["prompt_tensor_hash"] == hashes[i % 2]
            and r["full_text"] == "{" + r["generated_text"]
            and r["adapter_identity"] == e.adapter_hash
            and r["protocol_sha256"] == e.ident["protocol_sha256"]
            and all(r["sampling_parameters"][f] == v for f, v in SAMPLING.items())
            and digest(x["s"]) == digest(oracle.score(t, r, i)),
            "view or scorer drift",
        )
    store(
        e.out / "views" / (k + ".json"),
        dict(key=k, hashes=hashes, alternate_ids=alt["input_ids"].tolist()),
    )
    store(path, part)
    return part


def routed_rows(e, groups, *args):
    for row in NATIVE_ROWS(e, groups, *args):
        k = groups[row["slot"]]["key"]
        if row["draw"] % 2:
            ids, routing, _ = e.views[k]
            inputs = dict(row["inputs"], input_ids=ids)
            if row["draw"] == 1:
                need(
                    preflight.tensor_hash(inputs) == routing["input_tensor_hash"],
                    "training prefix drift",
                )
            row = dict(row, inputs=inputs)
        yield row


def main(rank):
    need(rank in (0, 1) and ROOT.name == "sr_rule_gemma_online8_20261231", "scope")
    arm = optimize.ARMS[rank]
    folder = ROOT / arm
    driver.P = B / "plan"
    proto, inputs, jobs, arms, _ = driver.manifest()
    batches = arms[arm][:8]
    keys = [m["input_key"] for batch in batches for m in batch]
    need(len(set(keys)) == len(keys) == 128, "train coverage")
    inputs = {k: inputs[k] for k in keys}
    jobs = {k: jobs[k] for k in keys}
    dev = {
        t["key"]: t
        for t in read(driver.OLD / "kit/targets_private.jsonl")
        if t["key"].startswith("B.DEV.")
    }
    need(list(dev) == [f"B.DEV.{i:04}" for i in range(64)], "DEV")
    for k, t in dev.items():
        inputs[k] = t
        jobs[k] = dict(**locked.public(t), key=k, phase="D0", n=1, rng=str(t["seeds"][0]))
    identity = dict(
        experiment="ONLINE8",
        code=sha(ROOT / "CODE.sha256"),
        origin=sha(B / "registration.json"),
        dev=sha(driver.OLD / "kit/targets_private.jsonl"),
        jobs=digest(jobs),
        train_steps=8,
        eval_steps=[4, 8],
    )
    e = driver.engine(folder, proto, inputs, jobs)
    prev = load(driver.OLD / "logs/preflight.json")["inputs"]
    e.proof["inputs"].update({k: prev[k] for k in dev})
    (folder / "views").mkdir(exist_ok=True)
    attach_views(e)
    optimize._rows = routed_rows
    tr = optimize.Trainer(e, folder, arm, identity)
    panel = tests(e)
    if not tr.completed:
        store(folder / "start.json", dict(policy=tr.policy, probe=probe(e.model, panel)))
    for n, batch in enumerate(batches, 1):
        if n > tr.completed:
            driver.bind(e, "START" if n == 1 else arm, n - 1, tr.policy, identity)
            parts = [train_group(e, m["input_key"]) for m in batch]
            tr.advance(n, parts, batch)
            print("COMMIT", n, tr.policy, flush=True)
        if n in (4, 8):
            if tr.completed == n:
                evaluate(e, arm, n, tr.policy, identity, dev)
                store(
                    folder / f"probe{n}.json", dict(policy=tr.policy, probe=probe(e.model, panel))
                )
            need(
                (folder / f"probe{n}.json").exists() and (ROOT / f"{arm}_{n}/done.json").exists(),
                "missing DEV",
            )
    need(tr.completed == 8, "length")
    data = (x for k in keys for x in load(folder / "parts" / (k + ".json"))["items"])
    proof = driver.ledger(folder / "train.jsonl", data, 1024)
    store(folder / "done.json", dict(identity=identity, sha=proof, step=8, policy=tr.policy))
    print("DONE", arm, proof)


if __name__ == "__main__":
    main(int(sys.argv[1]))
