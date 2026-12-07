"""Freeze finite candidate sets and the matched natural/forced behavior panels."""
from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

NAMESPACE = "SRRM20261207"
STRUCTURES = ("2_choose_1", "3_choose_1", "3_choose_2", "4_choose_2")
SPLITS = {"CALIB": 8, "PROBE_CONFIRM": 32, "PROBE_SERIALIZATION": 8}


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def seed(*parts):
    digest = hashlib.sha256(compact((NAMESPACE, *parts)).encode()).hexdigest()
    return int(digest[:16], 16) % (2**63 - 1)


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)


def selected_order(labels):
    return tuple(sorted(labels, key=lambda s: s.encode("utf-8")))


def candidates(case, full=False):
    """SOURCE keeps every induced class. EXEC shares identical non-boundary facts."""
    task, orders = case["task"], case["orders"]
    world = task["world"]
    names = world["categories"]
    boundary = tuple(name for name in names if name in set(task["boundary"]))
    boundary_list = tuple(name for name in orders["conflict_order"] if name in boundary)
    nonboundary = [i for i, name in enumerate(names) if name not in boundary]
    slots = [i for i, name in enumerate(names) if name in boundary]
    r = task["required_from_boundary"]
    better = task["strictly_better"]

    def induced(order):
        return selected_order((*better, *order[:r]))

    chart_class, list_class = induced(boundary), induced(boundary_list)
    if chart_class == list_class or len(names) != 8 or not 1 <= r < len(boundary):
        raise ValueError("Probe requires a genuine eight-category chart/list conflict")
    cells = {series: dict(zip(names, world["series"][series], strict=True))
             for series in ("Alpha", "Beta")}
    if sum(cells["Beta"][x] for x in chart_class) == sum(cells["Beta"][x] for x in list_class):
        raise ValueError("Probe chart/list answers coincide")

    def evidence(series, order):
        return [dict(series=series, category=name, value=cells[series][name]) for name in order]

    def boundary_order(order):
        result = list(names)
        for i, name in zip(slots, order, strict=True):
            result[i] = name
        return result

    source = []
    for order in itertools.permutations(boundary):
        source.append(dict(text=compact(evidence("Alpha", boundary_order(order))),
                           induced=induced(order)))
    expected = math.factorial(r) * math.factorial(len(boundary) - r)
    if set(Counter(row["induced"] for row in source).values()) != {expected}:
        raise ValueError("Unequal SOURCE equivalence class size")

    placebo = list(names)
    i, j = nonboundary[:2]
    if i == j or {i, j} - set(nonboundary):
        raise ValueError("EXEC placebo requires two distinct non-boundary positions")
    placebo[i], placebo[j] = placebo[j], placebo[i]
    families = {"source": {"context": '{"evidence":', "candidates": source}}
    selected = []
    for group in (chart_class, list_class):
        canonical = [group, tuple(reversed(group))]
        variants = itertools.permutations(group) if full else canonical
        for variant in variants:
            selected.append(dict(text=compact(variant), induced=group, primary=variant in canonical))
    for view, alpha in (("chart", names), ("list", boundary_order(boundary_list)), ("placebo", placebo)):
        facts = evidence("Alpha", alpha) + evidence("Beta", names)
        families[view] = {"context": '{"evidence":' + compact(facts) + ',"selected":',
                          "candidates": selected}
    if full:
        del families["source"]
    return dict(chart_selected=chart_class, list_selected=list_class, families=families)


def _lse(values):
    largest = max(values)
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Nonfinite candidate log probability")
    return largest + math.log(sum(math.exp(x - largest) for x in values))


def metrics(plan, scores, *, primary_only=False):
    """Aggregate complete sequence masses by induced selected set, in nats."""
    chart, alternate = map(tuple, (plan["chart_selected"], plan["list_selected"]))
    result = {}
    for name, family in plan["families"].items():
        by_class = defaultdict(list)
        for cand, score in zip(family["candidates"], scores[name], strict=True):
            if primary_only and not cand.get("primary", True):
                continue
            by_class[tuple(cand["induced"])].append(score["logprob"])
        masses = {group: _lse(vals) for group, vals in by_class.items()}
        total = _lse(list(masses.values()))
        result[name] = dict(margin=masses[chart] - masses[alternate], logmass=total,
                            q_chart=math.exp(masses[chart] - total),
                            q_list=math.exp(masses[alternate] - total),
                            classes=[dict(selected=g, logmass=m, q=math.exp(m-total))
                                     for g, m in masses.items()])
    result["exec_M"] = result["chart"]["margin"] - result["list"]["margin"]
    result["placebo_M"] = result["chart"]["margin"] - result["placebo"]["margin"]
    return result


def freeze_probe_panel(bundle, run, *, occupied_keys=(), font=None):
    """Build panel before any model access. Returns a manifest and content digest."""
    from . import data

    directory = Path(run) / "probe_inputs"
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "probe_cases.jsonl"
    used = set(occupied_keys)
    roots = {split: {} for split in SPLITS}
    for split, count in SPLITS.items():
        for structure in STRUCTURES:
            ids = [f"{NAMESPACE}_{split}_{structure}_{i:03d}" for i in range(count)]
            ordered = sorted(ids, key=lambda root: seed("PROBE_FREE", root))
            for i, root in enumerate(ids):
                roots[split][root] = (structure, i, ordered.index(root))
    with tempfile.NamedTemporaryFile("w", dir=directory, delete=False) as stream:
        for split, ids in roots.items():
            for root, (structure, i, rank) in ids.items():
                slot = dict(root_id=root, structure=structure, slot=i, planned_conflict=True,
                            direction=("largest", "smallest")[i % 2], aggregate=("sum", "mean")[i//2 % 2],
                            permutation_seed=seed("ORDER", "A_TIES", split, structure, i))
                for attempt in range(1000):
                    slot["world_seed"] = seed("A_TIES", split, structure, i, attempt)
                    chart = data.build_a_case(bundle, slot, authority="chart")
                    key = data.world_query_key(chart["task"])
                    if key not in used:
                        break
                else:
                    raise ValueError("Exhausted structural deduplication attempts for " + root)
                used.add(key)
                for authority in ("chart", "list"):
                    case = chart if authority == "chart" else data.case_from_a_task(bundle, chart["task"], chart["orders"], order="conflict", authority="list")
                    if data.world_query_key(case["task"]) != key:
                        raise ValueError("Chart/list authority views no longer share their world")
                    item = data.materialize(bundle, case, directory / "images", font=font)
                    public = {k: item[k] for k in ("prompt", "image_file", "image_sha256", "assistant_prefill")}
                    plan = candidates(case, full=split == "PROBE_SERIALIZATION")
                    stream.write(compact(dict(root_id=root, split=split, structure=structure, authority=authority,
                                              unlabeled_world_query_key=key, input_id=item["input_id"],
                                              private_case=item["private_case"], public=public, plan=plan,
                                              free_rank=rank, attempt=attempt)) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, manifest)
    return {"path": str(manifest.resolve()), "sha256": file_sha(manifest)}
