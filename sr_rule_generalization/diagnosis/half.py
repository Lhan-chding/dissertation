"""One fixed midpoint between the two historical chart policy coefficients."""

import sys
from pathlib import Path

import locked
from mm_core import training as ops
from plan import load, read, sha
from replay import DEV, B, checkpoint
from runner import store

from sr_rule_generalization.formal import driver, optimize
from sr_rule_generalization.formal.schedule import need

ROOT = Path.cwd()
NATIVE = optimize._group


def scaled(*args):
    group = NATIVE(*args)
    need(group["arm"] == "M50" and group["step"] <= 8, "pilot scope")
    factor = 0.5 if group["side"] == "C" else 1.0
    return dict(group, policy_scale=factor, A_used=[v * factor for v in group["A_raw"]])


def evaluate(engine, name, n, policy, identity, dev):
    folder = ROOT / f"{name}_{n}"
    folder.mkdir(exist_ok=True)
    old = engine.out, engine.traces
    engine.out, engine.traces = folder, folder / "traces"
    for f in ("parts", "traces"):
        (folder / f).mkdir(exist_ok=True)
    driver.bind(engine, name, n, policy, identity)
    answers = [driver.rollout(engine, k)["items"][0] for k in dev]
    proof = driver.ledger(folder / "eval.jsonl", answers, 64)
    need(ops.state_hash(ops.trainable_state(engine.model)) == policy, "eval policy drift")
    store(folder / "done.json", dict(arm=name, step=n, policy=policy, sha=proof, identity=identity))
    print("DEV", name, n, proof, flush=True)
    engine.out, engine.traces = old


def main(rank):
    need(rank in (0, 1) and ROOT.name == "sr_rule_gemma_c_half8_20261231", "scope")
    driver.P = B / "plan"
    proto, inputs, jobs, arms, _ = driver.manifest()
    prev = load(DEV / "logs/preflight.json")["inputs"]
    dev = {
        r["key"]: r
        for r in read(DEV / "kit/targets_private.jsonl")
        if r["key"].startswith("B.DEV.")
    }
    need(list(dev) == [f"B.DEV.{i:04}" for i in range(64)], "DEV coverage")
    for k, t in dev.items():
        need(t["block"] == "DEV" and k not in jobs and len(t["seeds"]) == 1, "DEV")
        inputs[k] = t
        jobs[k] = dict(**locked.public(t), key=k, phase="D0", n=1, rng=t["seeds"][0])
    identity = dict(
        experiment="CHALF8_DEV",
        code=sha(ROOT / "LOCK.sha256"),
        origin=sha(B / "registration.json"),
        dev=sha(DEV / "kit/targets_private.jsonl"),
        train_steps=8,
        eval_steps=[4, 8],
        factors={"C": 0.5, "X": 1.0},
    )
    folder = ROOT / ("half" if not rank else "controls")
    engine = driver.engine(folder, proto, inputs, jobs)
    engine.proof["inputs"].update({k: prev[k] for k in dev})
    if rank:
        params = {k: p for k, p in engine.model.named_parameters() if p.requires_grad}
        for n in (4, 8):
            for arm in ("M50", "MZERO_C"):
                saved = checkpoint(arm, n)
                optimize._install(params, saved["policy"])
                evaluate(engine, arm, n, ops.state_hash(saved["policy"]), identity, dev)
        return
    optimize._group = scaled
    tr = optimize.Trainer(engine, folder, "M50", identity)
    for n, batch in enumerate(arms["M50"][:8], 1):
        if n > tr.completed:
            driver.bind(engine, "half", n - 1, tr.policy, identity)
            items = [driver.rollout(engine, m["input_key"]) for m in batch]
            tr.advance(n, items, batch)
            print("COMMIT", n, tr.policy, flush=True)
        if n in (4, 8):
            if n == tr.completed:
                evaluate(engine, "half", n, tr.policy, identity, dev)
            else:
                need((ROOT / f"half_{n}/done.json").is_file(), "missing interim evaluation")
    need(tr.completed == 8, "pilot length")
    data = (
        x
        for b in arms["M50"][:8]
        for m in b
        for x in load(folder / "parts" / (m["input_key"] + ".json"))["items"]
    )
    proof = driver.ledger(folder / "train.jsonl", data, 1024)
    store(folder / "done.json", dict(identity=identity, sha=proof, step=8, policy=tr.policy))


if __name__ == "__main__":
    main(int(sys.argv[1]))
