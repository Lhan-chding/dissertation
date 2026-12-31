"""Isolate the only additional direct feedback group, keeping the remaining suffix online."""

import shutil
import sys
from pathlib import Path

import half
import locked
import torch
from mm_core import training as ops
from plan import load, read, sha
from replay import DEV, B, checkpoint
from runner import store

from sr_rule_generalization.formal import driver, optimize
from sr_rule_generalization.formal.schedule import need

ROOT = Path.cwd()
SOURCE = ROOT.parent / "sr_rule_gemma_c_half8_20261231"
PARENT = SOURCE / "half"
KEY = "B.M50.07.04"


def omit(*args):
    g = half.scaled(*args)
    if g["input_key"] == KEY:
        need(g["side"] == "X" and g["variant"] == "D" and sum(g["J"]) == 1, "direct group")
        return dict(g, policy_keep=0, policy_scale=0.0, A_used=[0.0] * 8)
    return g


def main(rank):
    need(rank in (0, 1) and ROOT.name == "sr_rule_gemma_test7_20261231", "scope")
    driver.P = B / "plan"
    proto, inputs, jobs, arms, _ = driver.manifest()
    dev = {
        r["key"]: r
        for r in read(DEV / "kit/targets_private.jsonl")
        if r["key"].startswith("B.DEV.")
    }
    need(list(dev) == [f"B.DEV.{i:04}" for i in range(64)], "DEV coverage")
    for k, t in dev.items():
        inputs[k] = t
        jobs[k] = dict(**locked.public(t), key=k, phase="D0", n=1, rng=t["seeds"][0])
    src = PARENT / "steps/06"
    parent = load(src / "COMMIT.json")
    update = load(src / "UPDATE.json")
    need(
        parent["identity"]["code"] == sha(SOURCE / "LOCK.sha256")
        and sha(src / "state.pt") == parent["files"]["state.pt"]
        and sha(src / "UPDATE.json") == parent["files"]["UPDATE.json"],
        "parent",
    )
    identity = dict(
        experiment="omit_new_direct",
        code=sha(ROOT / "LOCK.sha256"),
        parent=sha(src / "COMMIT.json"),
        key=KEY,
        steps=[7, 8],
    )
    folder = ROOT / ("omit" if not rank else "controls")
    e = driver.engine(folder, proto, inputs, jobs)
    prev = load(DEV / "logs/preflight.json")["inputs"]
    e.proof["inputs"].update({k: prev[k] for k in dev})
    if rank:
        params = {k: p for k, p in e.model.named_parameters() if p.requires_grad}
        for arm in ("M50", "half"):
            state = (
                checkpoint(arm, 6)
                if arm == "M50"
                else torch.load(src / "state.pt", map_location="cpu", weights_only=True)
            )
            optimize._install(params, state["policy"])
            half.evaluate(e, arm, 6, ops.state_hash(state["policy"]), identity, dev)
        return
    optimize._group = omit
    tr = optimize.Trainer(e, folder, "M50", parent["identity"])
    tr._restore(src / "state.pt", 6, update["restored_state_sha256"], parent["policy"])
    tr.policy, tr.previous, tr.completed = parent["policy"], identity["parent"], 6
    tr.identity = identity
    for n in (7, 8):
        batch = arms["M50"][n - 1]
        if n == 7:
            for m in batch:
                k = m["input_key"]
                for name in ("parts/" + k + ".json", "traces/" + k + ".pt"):
                    shutil.copyfile(PARENT / name, folder / name)
                need(
                    sha(folder / "traces" / (k + ".pt"))
                    == load(PARENT / "traces" / (k + ".json"))["sha256"],
                    "trace",
                )
        driver.bind(
            e,
            "half" if n == 7 else "omit",
            n - 1,
            tr.policy,
            parent["identity"] if n == 7 else identity,
        )
        items = [driver.rollout(e, m["input_key"]) for m in batch]
        tr.advance(n, items, batch)
        print("COMMIT", n, tr.policy)
    half.evaluate(e, "omit", 8, tr.policy, identity, dev)
    data = (
        x
        for b in arms["M50"][6:8]
        for m in b
        for x in load(folder / "parts" / (m["input_key"] + ".json"))["items"]
    )
    proof = driver.ledger(folder / "train.jsonl", data, 256)
    store(folder / "done.json", dict(identity=identity, sha=proof, step=8, policy=tr.policy))


if __name__ == "__main__":
    main(int(sys.argv[1]))
