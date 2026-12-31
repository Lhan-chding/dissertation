"""Original inputs, unmodified g0 weights, two correlated proposal distributions."""

import sys
from contextlib import contextmanager
from pathlib import Path

import locked
import torch
from mm_core import training as ops
from plan import digest, load, read, sha
from runner import store

from sr_rule_generalization.formal import driver
from sr_rule_generalization.formal.schedule import need

ROOT = Path.cwd()
BASE = Path("/projects/_ssd/varunssd/louis-ssvc")
B = BASE / "sr_rule_gemma_b24_20261230"
DEV = BASE / "sr_rule_gemma_step_20261230"
REFERENCE = "e08c6ff170ff9564642af6b7c289581a2542783b5b066430deeed73e5da399b3"
SCALE = 0.05


def engine(folder):
    need(
        Path("/projects/_hdd/varunhdd/louis-ssvc/sr_rule_gemma_explore8_20261231") == ROOT,
        "isolation",
    )
    driver.P, driver.OLD = B / "plan", DEV
    proto, inputs, jobs, arms, _ = driver.manifest()
    keys = [m["input_key"] for b in arms["M50"][:8] for m in b]
    need(len(set(keys)) == len(keys) == 128, "train coverage")
    inputs = {k: inputs[k] for k in keys}
    jobs = {k: jobs[k] for k in keys}
    dev = {
        t["key"]: t
        for t in read(DEV / "kit/targets_private.jsonl")
        if t["key"].startswith("B.DEV.")
    }
    need(list(dev) == [f"B.DEV.{i:04}" for i in range(64)], "DEV")
    for k, t in dev.items():
        inputs[k] = t
        jobs[k] = dict(**locked.public(t), key=k, phase="D0", n=1, rng=str(t["seeds"][0]))
    e = driver.engine(folder, proto, inputs, jobs)
    prev = load(DEV / "logs/preflight.json")["inputs"]
    e.proof["inputs"].update({k: prev[k] for k in dev})
    need(e.adapter_hash == REFERENCE, "g0")
    return e, keys, dev


@contextmanager
def proposal(e, mode):
    hits = {}
    handles = []

    def gate(module, args, value):
        if value.shape[1] == 1:
            return value
        image = e.prepared["inputs"]["mm_token_type_ids"].ne(0)
        need(value.ndim == 4 and value.shape[:2] == (8, image.shape[1]), "prefill")
        k = e.job_spec["key"]
        hits[k] = hits.get(k, 0) + 1
        return torch.where(image[:, :, None, None], value * SCALE, value)

    try:
        if mode == "V":
            for m in e.model.modules():
                if type(m).__name__ == "Gemma4TextAttention" and not m.is_kv_shared_layer:
                    handles.append(m.v_norm.register_forward_hook(gate))
            need(len(handles) > 0, "no text value projection")
        yield hits, len(handles)
    finally:
        for h in handles:
            h.remove()


def main(rank):
    need(rank in (0, 1), "worker")
    mode = "NV"[rank]
    folder = ROOT / mode
    need(not (folder / "done.json").exists(), "complete")
    e, keys, _ = engine(folder)
    identity = dict(
        role=mode,
        code=sha(ROOT / "BANK.sha256"),
        base=driver.PIN,
        origin=sha(B / "registration.json"),
        scale=SCALE if mode == "V" else 1.0,
        jobs=digest(e.jobs),
    )
    driver.bind(e, "START", 0, REFERENCE, identity)
    # Distinct sampling registration. Step one is generated at the same seed,
    # never copied from the former single-proposal rollout cache.
    for k in keys:
        t = e.meta[k]
        t["source_step"] = t.pop("step")
    with proposal(e, mode) as (hits, layers):

        def generate():
            for k in keys:
                part = driver.rollout(e, k)
                if hits.get(k) is not None:
                    need(hits[k] == layers, "prefill count")
                for x in part["items"]:
                    yield dict(x, proposal=mode, value_scale=identity["scale"])

        proof = driver.ledger(folder / "answers.jsonl", generate(), 1024)
    need(
        ops.state_hash(ops.trainable_state(e.model)) == REFERENCE
        and (mode == "N" or (len(hits) == 128 and all(v == layers for v in hits.values()))),
        "proposal exposure",
    )
    store(
        folder / "done.json",
        dict(identity=identity, sha=proof, hits=hits, layers=layers, g0=REFERENCE, job=e.job),
    )
    print("DONE", mode, layers, proof)


if __name__ == "__main__":
    main(int(sys.argv[1]))
