"""One fixed public proposal per GPU, original task scorer on both."""

import sys
from pathlib import Path

import locked
from design import need, proposal
from plan import digest, load, read, sha
from runner import store

from sr_rule_gemma_pilot import preflight
from sr_rule_generalization.formal import driver

ROOT = Path.cwd()
B = ROOT.parent / "sr_rule_gemma_b24_20261230"
OLD = driver.OLD


def setup():
    need(ROOT.name == "sr_rule_gemma_repair8_20261231", "isolated run")
    driver.P = B / "plan"
    proto, inputs, jobs, arms, _ = driver.manifest()
    keys = [m["input_key"] for b in arms["M50"][:8] for m in b]
    need(len(keys) == len(set(keys)) == 128, "scope")
    return proto, {k: inputs[k] for k in keys}, {k: jobs[k] for k in keys}


def engine(folder):
    proto, inputs, jobs = setup()
    dev = {
        t["key"]: t
        for t in read(OLD / "kit/targets_private.jsonl")
        if t["key"].startswith("B.DEV.")
    }
    need(list(dev) == [f"B.DEV.{i:04}" for i in range(64)], "DEV")
    prev = load(OLD / "logs/preflight.json")["inputs"]
    for k, t in dev.items():
        inputs[k] = t
        jobs[k] = dict(**locked.public(t), key=k, phase="D0", n=1, rng=t["seeds"][0])
    e = driver.engine(folder, proto, inputs, jobs)
    e.proof["inputs"].update({k: prev[k] for k in dev})
    return e, dev


def main(side):
    need(side in ("C", "X"), "proposal")
    folder = ROOT / side
    proto, inputs, jobs = setup()
    need(not (folder / "done.json").exists(), "already sampled")
    for k, t in inputs.items():
        prompt = proposal(jobs[k]["prompt"], side)
        inputs[k] = dict(
            t, prompt=prompt, old_input_id=digest(["R8", t["old_input_id"], side, prompt])
        )
        # These are fresh inference requests, not the original first-step cache.
        inputs[k]["source_step"] = inputs[k].pop("step")
        jobs[k] = dict(jobs[k], prompt=prompt)
    identity = dict(role=side, base=driver.PIN, code=sha(ROOT / "BANK.sha256"), jobs=digest(jobs))
    store(folder.parent / (side + ".json"), identity)
    e = driver.engine(folder, proto, inputs, jobs)
    driver.bind(e, "START", 0, e.adapter_hash, identity)

    def generate():
        for k, j in jobs.items():
            _, routing = preflight.encode(
                e.processor, {f: j[f] for f in ("image", "prompt", "assistant_prefill")}
            )
            e.proof["inputs"][k] = routing
            part = driver.rollout(e, k)
            yield from part["items"]

    proof = driver.ledger(folder / "answers.jsonl", generate(), 1024)
    store(
        folder / "done.json",
        dict(sha=proof, identity=identity, n=1024, g0=e.adapter_hash, job=e.job),
    )
    print("DONE", side, proof)


if __name__ == "__main__":
    main("CX"[int(sys.argv[1])])
