"""Compile the study CSVs into one dependency graph, including shared prefixes."""

import json
from collections import Counter
from itertools import product
from pathlib import Path

from .common import BUNDLE, CAMPAIGN, OLD, PLAN, RUN, SEED, TASKS, read, records, require, save, sha

Q = RUN / "queue"
OLD_ARMS = {"C100", "M50", "MZERO_L", "ALIGN", "PLACEBO", "START"}
RESTORE = {4: 6, 6: 6, 10: 14, 12: 14, 14: 14, 18: 22, 20: 22, 22: 22}


def state_path(task, parent, arm, step):
    if parent == "legacy_b0":
        return None
    name = f"{task}_{parent}_{arm}"
    if arm in OLD_ARMS:
        path = OLD / "paths" / TASKS[task] / parent / "r1" / ("M50" if arm == "START" else arm)
        if task == "B" and step in RESTORE:
            path = RUN / "restored" / name
    else:
        path = RUN / "paths" / name
    return path / f"step-{step:03d}" / "state.pt"


def graph():
    jobs = {}
    runs = {r["run_id"]: r for r in records("runs")}
    e1 = {r["tag"]: r for r in records("e1")}

    def add(name, op, phase, cards, deps=(), **kwargs):
        require(name not in jobs, f"Duplicate task {name}")
        jobs[name] = dict(op=op, phase=phase, cards=cards, deps=list(deps), **kwargs)
        return name

    def source(t, p, a, s):
        run = f"{t}_{p}_{a}"
        if run in runs:
            return runs[run]["phase"], [f"train-{run}-{s:02d}"]
        if t == "B" and s in RESTORE:
            return "P2", [f"restore-{run}-{RESTORE[s]}"]
        return "P1", []

    def anchor(row):
        return row["task"], row["parent"], row["anchor"], int(row["pre"])

    for a, t, p in product(("M50", "MZERO_L"), "AB", ("b0", "b1")):
        add(f"replay-{t}_{p}_{a}", "replay", "P0", 2, args=[t, p, a])
    for p, a in product(("b0", "b1"), ("M50", "MZERO_L", "C100")):
        for step in (6, 14, 22):
            add(f"restore-B_{p}_{a}-{step}", "restore", "P2", 2, args=["B", p, a, step])
    for name, r in runs.items():
        start, stop = int(r["from_step"]), int(r["last_step"])
        require(
            name == f"{r['task']}_{r['parent']}_{r['arm']}" and int(r["train_seed"]) == SEED,
            "Run identity mismatch",
        )
        _, deps = source(r["task"], r["parent"], r["from_arm"], start)
        for step in range(start + 2, stop + 1, 2):
            unit = add(
                f"train-{name}-{step:02d}",
                "train",
                r["phase"],
                2,
                deps,
                args=[name, step - 1, step],
            )
            deps = [unit]
    for row in records("e0"):
        state = row["task"], row["parent"], row["arm"], int(row["step"])
        phase, deps = source(*state)
        add("probe-" + "_".join(map(str, state)), "e0", phase, 1, deps, row=row, state=state)
    for tag, row in e1.items():
        state = anchor(row)
        _, deps = source(*state)
        if row["branch"] != "PRE":
            if row["branch"] != "TRUE":
                deps.append("update-" + tag.split("_pre")[0] + f"_pre{int(row['pre']):02d}_TRUE")
            deps = [add("update-" + tag, "update", "P2", 2, deps, row=row, state=state)]
            state = tag
        add("measure-" + tag, "e1", "P2", 1, deps, row=row, state=state)
    for row in records("evaluation"):
        task, parent, arm, panel = (row[k] for k in ("task", "parent", "arm", "panel"))
        step = int(row["step"])
        state = task, parent, arm, step
        if panel == "E1_FREE":
            require(step == int(e1[arm]["pre"]) + int(e1[arm]["updates"]), "E1 step")
            measurement = jobs["measure-" + arm]
            state, phase, deps = measurement["state"], "P2", measurement["deps"]
        else:
            phase, deps = source(*state)
        pieces = 4 if panel == "MAIN2" else 1
        for shard in range(pieces):
            add(
                f"eval-{panel}-{task}_{parent}_{arm}-{step:02d}-{shard}",
                "eval",
                phase,
                1,
                deps,
                row=row,
                state=state,
                shard=shard,
                shards=pieces,
            )
    require(all(set(j["deps"]) <= jobs.keys() for j in jobs.values()), "Missing prerequisite")
    counts = Counter(j["op"] for j in jobs.values())
    require(
        all(
            counts[k] == v
            for k, v in dict(train=608, update=156, replay=8, e0=66, e1=168, restore=18).items()
        ),
        "Budget mismatch",
    )
    require(
        sum(int(j["row"]["answers"]) // j["shards"] for j in jobs.values() if j["op"] == "eval")
        == 206720,
        "Behavioral budget mismatch",
    )
    return jobs


def freeze():
    assets = read(RUN / "ASSETS.json")
    audit = read(RUN / "ASSET_AUDIT.json")
    require(assets["status"] == audit["status"] == "PASS", "P0 CPU checks incomplete")
    worlds = []
    for name, count in (("training_design", 3072), ("panels", 672)):
        rows = list(map(json.loads, (RUN / name / "worlds.jsonl").read_text().splitlines()))
        require(len(rows) == count, name)
        worlds.extend(rows)
    for key in ("unlabeled_world_query_key", "chart_fact_key", "root_id"):
        require(len({w[key] for w in worlds}) == len(worlds), f"Duplicate {key}")
    require(len(read(RUN / "mechanism/manifest.json")["anchors"]) == 12, "Missing E1 anchors")
    jobs = graph()
    for sub in ("done", "failures", "locks", "workers", "failed", "logs"):
        (Q / sub).mkdir(parents=True, exist_ok=True)
    save(Q / "plan.json", jobs, immutable=True)
    files = [
        "ASSETS.json",
        "ASSET_AUDIT.json",
        "resolved_bindings.json",
        "training_design/manifest.json",
        "panels/manifest.json",
        "mechanism/manifest.json",
        "queue/plan.json",
    ]
    code = Path(__file__).parent
    modules = "common registry dispatch submit train inputs panels evaluate mechanism".split()
    freeze = dict(
        campaign=CAMPAIGN,
        seed=SEED,
        old=str(OLD),
        bundle=str(BUNDLE),
        plan=str(PLAN),
        run=str(RUN),
        output_paths={
            d: str((RUN / d).resolve()) for d in ("paths", "mechanism", "evaluation", "restored")
        },
        inputs={name: sha(RUN / name) for name in files},
        training_manifest_sha256=sha(RUN / "training_design/manifest.json"),
        package=assets["plan"],
        lineage=assets["starts"],
        snapshot=assets["snapshot"],
        code={name: sha(code / (name + ".py")) for name in modules},
        definitions=dict(
            bootstrap=10000,
            seed=2026120791,
            primary="H1_interaction",
            equivalence_pp=5,
            chart_cost_pp=-3,
            contrast_file=sha(PLAN / "config/contrasts.json"),
        ),
        distinct_worlds=len(worlds),
        tasks=Counter(j["op"] for j in jobs.values()),
    )
    save(RUN / "DESIGN_FREEZE.json", freeze, immutable=True)
    print(freeze["tasks"])


if __name__ == "__main__":
    freeze()
