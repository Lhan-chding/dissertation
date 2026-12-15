"""Freeze feedback G8 inputs against committed M50 data before any new sampling."""
from __future__ import annotations

import fcntl
import importlib.util
import json
import tempfile
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from sr_rule_mechanism.runtime import data

from .common import BUNDLE, OLD, PLAN, RUN, read, records, require, sha

BASE_SHA = "8c43fe2b8302f95cc29561755a3a01aa5f62b6730dea790e12ca33908598b5ac"
ASSIGN_SHA = "9f4b211da77908735238ef92810cc8683313e710be7d674945cd1c8968e134ce"
SEEDS = ("group_seed", "world_seed", "permutation_seed")


def rows(path):
    with path.open(encoding="utf8") as stream:
        yield from map(json.loads, stream)


def distances(names, order):
    require(sorted(names) == sorted(order), "invalid order")
    p = [names.index(label) for label in order]
    return (sum(i != x for i, x in enumerate(p)),
            sum(x > y for i, x in enumerate(p) for y in p[i + 1:]),
            sum(abs(i - x) for i, x in enumerate(p)))


def check_case(case, variant):
    """Check both oracles with exact arithmetic independent of the task builders."""
    t, gold, auth = case["task"], case["gold"], case["authority"]
    w, q = t["world"], t["query"]
    names, series = w["categories"], w["series"]
    beta = dict(zip(names, series["Beta"], strict=True))
    require(len(names) == len(beta) == 8, "expected eight named categories")
    if case["task_name"] == "A_TIES":
        order, orders = case["audit"]["list_order"], case["orders"]
        sign = {"smallest": 1, "largest": -1}[q["direction"]]
        alpha = dict(zip(names, series["Alpha"], strict=True))
        ranked = sorted(names, key=lambda c: sign * alpha[c])
        boundary = [c for c in names if alpha[c] == alpha[ranked[q["k"] - 1]]]
        require(boundary == t["boundary"], "boundary differs")
        chart = ranked[:q["k"]]
        alt = sorted(order, key=lambda c: sign * alpha[c])[:q["k"]]
        require((set(chart) != set(alt)) == (variant == "D") and
                (sum(map(beta.get, chart)) != sum(map(beta.get, alt))) == (variant == "D"),
                "selection / answer disagreement differs from variant")
        if variant == "E":
            require(order == names, "E must follow the axis")
        else:
            d, p = orders["conflict_order"], orders["placebo_order"]
            require(order == (p if variant == "P" else d) and p != names and
                    [c for c in p if c in boundary] == boundary and
                    distances(names, d) == distances(names, p), "invalid D/P match")
        selected = {"chart": chart, "list": alt}[auth]
        values = beta
    else:
        selected, report = q["selected_categories"], t["report_beta"]
        deltas = [(report[c] - beta[c]) * t["delta_sign"] for c in selected]
        require((variant == "D" and min(deltas) > 0 and len(set(deltas)) > 1)
                or (variant == "E" and report == beta), "invalid report deltas")
        values = {"chart": beta, "report": report}[auth]
    bindings = {c: Fraction(values[c]) for c in selected}
    answer = sum(bindings.values()) / {"sum": 1, "mean": len(selected)}[q["aggregate"]]
    require(sorted(gold["selected"]) == sorted(selected) and Fraction(gold["answer"]) == answer
            and {c: Fraction(v) for c, v in gold["bindings"].items()} == bindings,
            "authorized gold differs from exact oracle")


def _legacy_step(task, parent, step, meta):
    result = {}
    for arm in (("M50", "C100", "PLACEBO") if task == "A_TIES" else ("M50", "C100")):
        rel = data._step_file(task, parent, 1, arm, step)
        path = OLD / "training_design" / rel
        require(sha(path) == meta["step_files"][rel], "changed legacy inputs " + rel)
        batch = list(rows(path))
        require([g["slot"] for g in batch] == list(range(16)), "invalid legacy batch")
        for g in batch:
            g["image_file"] = str(OLD / g["image_file"])
        result[arm] = batch
    directory = OLD / "paths" / task / parent / "r1/M50" / f"step-{step:03d}"
    commit = json.loads((directory / "COMMIT.json").read_text())
    path = directory / "CASES.jsonl"
    require(sha(path) == commit["artifact_sha256"][path.name], "changed committed cases")
    actual = {g["group_id"]: g for g in rows(path)}
    require(len(actual) == 16 and all(actual.get(g["group_id"]) == g for g in result["M50"]),
            "M50 committed inputs differ from training_design")
    return result


def _exclusions():
    keys, facts, _ = data._historical_indexes(BUNDLE)
    keys = set(keys)
    facts = set(facts)
    for r in rows(OLD / "training_design/cases_private.jsonl"):
        t = r["task"]
        keys.add(data.world_query_key(t))
        facts.add(data._chart_fact_key(t))
    keys.update(rows(OLD / "evaluation/freeze/world_keys.jsonl"))
    for r in rows(OLD / "evaluation/freeze/cases.jsonl"):
        t = r["materialized"]["private_case"]["task"]
        keys.add(data.world_query_key(t))
        facts.add(data._chart_fact_key(t))
    for r in rows(OLD / "probe_inputs/probe_cases.jsonl"):
        t = r["private_case"]["task"]
        keys.add(data.world_query_key(t))
        facts.add(data._chart_fact_key(t))
    return keys, facts


def _materialize(slot, variant, auth, base, promoted):
    if slot["task"] == "A_TIES":
        choice = {"D": "conflict", "E": "chart" if slot["planned_conflict"] else "conflict",
                  "P": "placebo"}[variant]
        if variant == "D" and not slot["planned_conflict"] and not promoted:
            promoted.update(data.modules(BUNDLE).pairs.pair_orders(base["task"], slot["permutation_seed"]))
        orders = promoted if variant == "D" and not slot["planned_conflict"] else base["orders"]
        case = data.case_from_a_task(BUNDLE, base["task"], orders, order=choice, authority=auth)
    else:
        case = data.case_from_b_task(BUNDLE, dict(base["task"], authority=auth))
    check_case(case, variant)
    return data.materialize(BUNDLE, case, RUN / "images")


def _check_template(slot, assignment, template, old):
    require(all(str(assignment[k]) == v for k, v in template.items())
            and assignment["source_slot_sha256"] == data.digest(slot)
            and assignment["source_group_id"] == slot["group_id"]
            and all(old[k] == slot[k] for k in slot if k not in ("arm", "group_id", "request_ids"))
            and old["authority"] == assignment["authority"]
            and old["group_id"] == slot["group_id"].replace("/TEMPLATE/", "/M50/")
            and old["request_ids"] == [old["group_id"] + f"/d{i:02d}" for i in range(8)]
            and sha(old["image_file"]) == old["image_sha256"], "legacy binding " + slot["root_id"])


def _build_slot(slot, plans, old, H, occupied):
    step = int(plans[0][1]["step"])
    extended = step > 24
    template = slot["root_id"]
    if extended:
        rid = f"SRRF20261215_{slot['task']}_{slot['parent']}_s{step:02d}_g{slot['slot']:02d}"
        slot = dict(slot, root_id=rid, step=step, **{k: int(plans[0][1][k]) for k in SEEDS},
                    draw_seeds=[H("ext", slot["task"][0], slot["parent"], step, slot["slot"], "draw", i)
                                for i in range(8)])
    is_a = slot["task"] == "A_TIES"
    auth_x = "list" if is_a else "report"
    base = (data.build_a_case if is_a else data.build_b_case)(BUNDLE, slot)
    t = base["task"]
    key, fact = data.world_query_key(t), data._chart_fact_key(t)
    if extended:
        keys, facts = occupied
        require(key not in keys and fact not in facts, "P4 duplicate " + slot["root_id"])
        keys.add(key)
        facts.add(fact)
    m = data.modules(BUNDLE)
    cache, promoted = {}, {}

    def view(variant, auth):
        if (variant, auth) not in cache:
            c = _materialize(slot, variant, auth, base, promoted)
            cache[variant, auth] = c
        return cache[variant, auth]

    if not extended:
        for arm, g in old.items():
            v = ("P" if arm == "PLACEBO" else "D") if slot["planned_conflict"] else "E"
            c = view(v, g["authority"])
            # Legacy PLACEBO labels an unchanged E ordering with its own audit channel.
            fields = ["input_id", "image_sha256", "prompt", "assistant_prefill"]
            if arm != "PLACEBO" or v == "P":
                fields += ["case_id", "private_case"]
            require(all(g[k] == c[k] for k in fields), f"{arm} reconstruction differs {template}")

    out = []
    for run, plan in plans:
        require(all(slot[k] == int(plan[k]) for k in SEEDS), "unpaired G8 stream")
        v, auth = plan["variant"], {"X": auth_x, "C": "chart"}[plan["authority"]]
        c = view(v, auth)
        gid = f"SRRF20261215/TRAIN/{run['run_id']}/s{step:02d}/g{slot['slot']:02d}"
        group = dict(slot, **c, schema="srrf-training-slot-v1", arm=run["arm"], run_id=run["run_id"],
                     group_id=gid, request_ids=[gid + f"/d{i:02d}" for i in range(8)],
                     template_root=template, planned_conflict=v == "D", variant=v,
                     policy_keep=int(plan["policy_keep"]), kl_keep=int(plan["kl_keep"]))
        out.append(group)
    for v in {k[0] for k in cache}:
        left, right = view(v, "chart"), view(v, auth_x)
        templates = m.templates[slot["task"]]["canonical"]
        require(data.replace_one(left["prompt"], templates["chart"], templates[auth_x]) == right["prompt"]
                and left["image_sha256"] == right["image_sha256"]
                and left["assistant_prefill"] == right["assistant_prefill"], "authority pair differs")
    world = dict(root_id=slot["root_id"], template_root=template, unlabeled_world_query_key=key,
                 chart_fact_key=fact, world_seed=slot["world_seed"],
                 accepted_seed=t.get("master_seed", t.get("seed")),
                 structural_attempt=t.get("structural_attempt", 0),
                 promoted_feasible_pool=promoted.get("feasible_conflict_pool"))
    return world, out


def _construct(stage):
    spec = importlib.util.spec_from_file_location("feedback_schedule", PLAN / "tools/schedules.py")
    schedule = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(schedule)
    schedule.verify(PLAN / "config")
    matrix = {r["run_id"]: r for r in records("runs")}
    templates = {r["root_id"]: r for r in records("legacy_slots")}
    index = defaultdict(list)
    for plan in records("slots"):
        index[plan["template_root"], int(plan["step"]) > 24].append((matrix[plan["run_id"]], plan))
    cfg = BUNDLE / "config"
    require(sha(cfg / "base_slots.jsonl") == BASE_SHA and
            sha(cfg / "authority_assignment/m50_assignment.jsonl") == ASSIGN_SHA, "legacy schedule SHA")
    slots, assignment = data._schedule(BUNDLE)
    src = OLD / "training_design/manifest.json"
    require(sha(src) == read(OLD / "DESIGN_FREEZE.json")["training_manifest"]["sha256"], "old manifest")
    meta = read(src)
    occupied = _exclusions()
    files, streams, worlds = {}, set(), []
    for task, parent, replicate, step in sorted(slots):
        if replicate != 1:
            continue
        old = _legacy_step(task, parent, step, meta)
        batches = defaultdict(list)
        for slot in sorted(slots[task, parent, replicate, step], key=lambda r: r["slot"]):
            rid = slot["root_id"]
            actual = {arm: batch[slot["slot"]] for arm, batch in old.items()}
            _check_template(slot, assignment[rid], templates[rid], actual["M50"])
            for extended in (False, True):
                world, groups = _build_slot(slot, index.pop((rid, extended)), actual, schedule.H, occupied)
                worlds.append(world)
                streams.add(groups[0]["group_seed"])
                for g in groups:
                    batches[g["run_id"], g["step"]].append(g)
        for (name, cursor), batch in batches.items():
            require([g["slot"] for g in batch] == list(range(16)), "batch order")
            rel = f"groups/{name}/s{cursor:02d}.jsonl"
            path = stage / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(map(data._line, batch)))
            files[rel] = sha(path)
        if step % 8 == 0:
            print("FROZEN", task, parent, step, len(files), flush=True)
    require(not index and len(files) == 1216 and len(streams) == len(worlds) == 3072, "training coverage")
    path = stage / "worlds.jsonl"
    path.write_text("".join(map(data._line, worlds)))
    manifest = dict(schema="srrf-inputs-v1", step_files=files, worlds_sha256=sha(path),
                    old_manifest_sha256=sha(src), slots_sha256=sha(PLAN / "config/slots.csv"),
                    structural_retries=sum(int(w["structural_attempt"] > 0) for w in worlds),
                    promoted_conflicts=sum(w["promoted_feasible_pool"] is not None for w in worlds),
                    counts=dict(legacy=1536, extensions=1536, steps=1216, groups=19456, requests=155648))
    (stage / "manifest.json").write_text(data._line(manifest))


def freeze():
    RUN.mkdir(exist_ok=True, parents=True)
    design = RUN / "training_design"
    with (RUN / ".training_design.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not design.exists():
            with tempfile.TemporaryDirectory(dir=RUN) as tmp:
                stage = Path(tmp) / "design"
                _construct(stage)
                stage.rename(design)
        path = design / "manifest.json"
        meta = read(path)
        require(sha(PLAN / "config/slots.csv") == meta["slots_sha256"]
                and sha(design / "worlds.jsonl") == meta["worlds_sha256"]
                and len(meta["step_files"]) == 1216
                and all(sha(design / k) == v for k, v in meta["step_files"].items()), "changed inputs")
        return dict(path=str(path), sha256=sha(path), counts=meta["counts"])


def training_groups(run_id, step):
    design = RUN / "training_design"
    rel = f"groups/{run_id}/s{step:02d}.jsonl"
    files = read(design / "manifest.json")["step_files"]
    path = design / rel
    require(rel in files and sha(path) == files[rel], "unregistered or changed training step")
    batch = list(rows(path))
    require([g["slot"] for g in batch] == list(range(16)) and
            len({rid for g in batch for rid in g["request_ids"]}) == 128, "invalid 16G8 step")
    for g in batch:
        require(g["run_id"] == run_id and g["step"] == step and
                all(type(g[k]) is int and g[k] in (0, 1) for k in ("policy_keep", "kl_keep"))
                and Path(g["image_file"]).resolve().parent == (RUN / "images").resolve()
                and sha(g["image_file"]) == g["image_sha256"], "changed assignment/image")
    return batch


if __name__ == "__main__":
    print(json.dumps(freeze(), sort_keys=True))
