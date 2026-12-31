"""Original inputs, unmodified g0 weights, two correlated proposal distributions."""

import sys

import bank
from bank import REFERENCE, ROOT, B, engine, proposal
from mm_core import training as ops
from plan import digest, sha
from runner import store

from sr_rule_generalization.formal import driver
from sr_rule_generalization.formal.schedule import need


def main(rank):
    need(rank in (0, 1), "worker")
    mode = "V"
    bank.SCALE = (0.4, 0.65)[rank]
    folder = ROOT / ("V40", "V65")[rank]
    need(not (folder / "done.json").exists(), "complete")
    e, keys, _ = engine(folder)
    identity = dict(
        role=mode,
        code=sha(ROOT / "RETRY.sha256"),
        base=driver.PIN,
        origin=sha(B / "registration.json"),
        scale=bank.SCALE,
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
        and (len(hits) == 128 and all(v == layers for v in hits.values())),
        "proposal exposure",
    )
    store(
        folder / "done.json",
        dict(identity=identity, sha=proof, hits=hits, layers=layers, g0=REFERENCE, job=e.job),
    )
    print("DONE", mode, layers, proof)


if __name__ == "__main__":
    main(int(sys.argv[1]))
