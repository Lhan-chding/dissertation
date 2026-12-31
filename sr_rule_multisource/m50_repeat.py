"""Three paired repeats with independent training draws and the fixed original DEV."""

import argparse
import fcntl
import gc
import shutil
from contextlib import contextmanager
from pathlib import Path

from sr_rule_mechanism.runtime.training import load_json, object_sha, require, sha

from . import dev96, m50_fork, m50_panel, m50_report, step4

BASE = m50_panel.OUT
OUT = Path("m50repeat").resolve()
REPS = (1, 2, 3)
ARMS = ("ONE", "BI")


def schedules(train, dev):
    """Change only the native G8 RNG seed. Avoid collisions on low-32-bit RNGs too."""
    seen = {m50_panel.pilot.seed_for(row) & 0xFFFFFFFF for row in train + dev}
    plans = {}
    for rep in REPS:
        rows = []
        for r in train:
            value = int(object_sha(["M50-G8-repeat-v1", rep, r["key"], r["group_seed"]])[:15], 16)
            code = value & 0xFFFFFFFF
            require(code not in seen, "Repeated RNG stream")
            seen.add(code)
            rows.append(dict(r, group_seed=str(value)))
        plans[rep] = rows
    return plans


def prepare(ident, train, dev, freeze):
    old = load_json(BASE / "fork.json")
    require(
        old["trainer"] == sha(m50_fork.__file__)
        and old["report"] == sha(m50_report.__file__)
        and ident["panels"] == old["panels"] == object_sha([train, dev])
        and old["recipe"] == ident["recipe"] == step4.RECIPE
        and old["recipe"]["temperature"] == 1.0,
        "Original protocol changed",
    )
    plans = schedules(train, dev)
    campaign = dict(
        baseline=object_sha(old),
        dev=object_sha(dev),
        training={str(i): object_sha(rows) for i, rows in plans.items()},
        source=sha(__file__),
        estimand="BI minus ONE both-order Q3 per training repeat; mean of three new deltas",
    )
    if freeze:
        OUT.mkdir(exist_ok=True)
        dev96.stable(OUT / "plan.json", campaign)
    require(load_json(OUT / "plan.json") == campaign, "Different repeat plan")
    runs = {}
    for rep, rows in plans.items():
        dest = OUT / f"r{rep}"
        cfg = dict(
            ident,
            run=f"{ident['run']}-repeat-{rep}",
            panels=object_sha([rows, dev]),
            campaign=object_sha(campaign),
            repeat=rep,
        )
        if freeze:
            dest.mkdir(exist_ok=True)
            (dest / "data/img").mkdir(exist_ok=True, parents=True)
            for row in train + dev:
                img = Path("data/img") / (row["image_sha256"] + ".png")
                if not (dest / img).exists():
                    shutil.copyfile(BASE / img, dest / img)
            dev96.stable(dest / "train.jsonl", rows, True)
            dev96.stable(dest / "dev.jsonl", dev, True)
            dev96.stable(dest / "registration.json", cfg)
        require(
            load_json(dest / "registration.json") == cfg
            and m50_panel.read_rows(dest / "train.jsonl") == rows
            and m50_panel.read_rows(dest / "dev.jsonl") == dev,
            "Changed repeat inputs",
        )
        runs[rep] = (dest, cfg, rows)
    return runs


@contextmanager
def scope(dest, cfg):
    prev = (m50_panel.OUT, m50_panel.INITIAL, m50_panel.RUN, m50_fork.OUT, step4.KIT)
    try:
        m50_panel.OUT = m50_fork.OUT = dest
        m50_panel.INITIAL = dest / "shared"
        m50_panel.RUN = cfg["run"]
        yield
    finally:
        m50_panel.OUT, m50_panel.INITIAL, m50_panel.RUN, m50_fork.OUT, step4.KIT = prev


def run(a):
    assets, ident, train, dev = m50_panel.setup()
    runs = prepare(ident, train, dev, a.action == "freeze")
    for rep in REPS if a.rep is None else (a.rep,):
        dest, cfg, rows = runs[rep]
        with scope(dest, cfg):
            m50_panel.validate(rows, dev)
            step4.KIT = dest
            print(a.action, rep, object_sha(cfg), flush=True)
            if a.action == "freeze":
                continue
            if a.action == "shared":
                import torch

                m50_panel.shared(assets, cfg, rows, a.shard)
                gc.collect()
                torch.cuda.empty_cache()
                continue
            with (dest / f".{a.action}-{a.arm}-{a.shard}.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                reg, samples = m50_fork.registration(cfg, rows, a.action == "seal")
                if a.action == "train":
                    m50_fork.train(assets, reg, rows, a.arm, samples[a.arm])
                elif a.action == "eval":
                    m50_fork.evaluate(assets, reg, dev, a.arm, a.shard)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("freeze", "shared", "seal", "train", "eval"))
    ap.add_argument("--rep", type=int, choices=REPS)
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--shard", type=int, choices=range(4))
    a = ap.parse_args()
    require((a.shard is not None) == (a.action in ("shared", "eval")), "Check shard")
    require((a.arm is not None) == (a.action in ("train", "eval")), "Check arm")
    require(a.arm is None or a.rep in REPS, "Specify one training repeat")
    run(a)


if __name__ == "__main__":
    main()
