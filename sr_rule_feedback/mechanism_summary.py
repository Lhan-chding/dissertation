"""Offline E0/E1 conditional estimates. Parent averages and contrasts precede resampling."""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from functools import lru_cache
import os
from pathlib import Path
import tempfile

import numpy as np
from sr_rule_mechanism.runtime.probe_analysis import interval_weights
from .common import RUN, records, read, require, sha, save

ROOT = RUN / "mechanism"
OUT = RUN / "analysis"
FIELDS = ("task", "parent", "arm", "step", "branch", "tag", "panel", "metric", "view",
          "contrast", "roots", "estimate", "ci95_low", "ci95_high", "ci99_low", "ci99_high",
          "changed_rate", "changed_rate_x_conflict", "informative_x_groups", "d_target", "d_csource",
          "d_authsource", "gradient_norm_before_clip", "gradient_norm_after_clip", "parameter_update_norm",
          "replay", "receipt")


def _write(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=OUT, delete=False, newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(f.name, OUT / name)


@lru_cache(maxsize=8)
def _weights(strata):
    return interval_weights(list(strata))


def _estimate(values, label):
    """values maps (stratum, root) to the complete set of per-root readouts."""
    keys = sorted(values)
    strata = tuple(s for s, _ in keys)
    require(len(set(strata)) == 4 and set(Counter(strata).values()) == {len(keys) // 4},
            "Unbalanced mechanism bootstrap strata")
    columns = sorted(values[keys[0]])
    require(all(sorted(values[key]) == columns for key in keys), "Missing mechanism field")
    matrix = np.array([[values[key][col] for col in columns] for key in keys], dtype=float)
    require(np.isfinite(matrix).all(), "Nonfinite mechanism readout")
    ci = np.quantile(_weights(strata) @ matrix, [.025, .975, .005, .995], axis=0).T
    for (metric, view), point, (lo, hi, lo99, hi99) in zip(columns, matrix.mean(axis=0), ci, strict=True):
        yield dict(label, roots=len(keys), metric=metric, view=view, estimate=point,
                   ci95_low=lo, ci95_high=hi, ci99_low=lo99, ci99_high=hi99)


def _combine(panels, weights):
    require(panels and len(weights) == len(panels) and all(p.keys() == panels[0].keys() for p in panels),
            "Unmatched mechanism roots")
    out = {}
    for key, row in panels[0].items():
        require(all(p[key].keys() == row.keys() for p in panels), "Unmatched mechanism columns")
        out[key] = {col: sum(w * p[key][col] for p, w in zip(panels, weights, strict=True)) for col in row}
    return out


def _paired(values, count):
    require(len(values) == count, "Incomplete candidate root set")
    for row in values.values():
        require({side for _, side in row} == {"C", "X"}, "Missing authority")
        for metric in {m for m, _ in row}:
            c, x = row[metric, "C"], row[metric, "X"]
            row[metric, "U"], row[metric, "G"] = (c + x) / 2, c - x
    return dict(values)


def _teacher(path, row, design):
    payload = read(path)
    require(payload["status"] == "COMPLETE" and payload["identity"]["row"] == row
            and payload["identity"]["design_sha256"] == design, f"Wrong probe receipt {path}")
    count = int(row.get("roots", row.get("probe_roots")))
    values = defaultdict(dict)
    for r in payload["rows"]:
        key = (r["structure"], r["root_id"])
        side = "C" if r["authority"] == "chart" else "X"
        require(("source_M", side) not in values[key] and sha(Path(r["path"])) == r["sha256"],
                "Duplicate candidate or changed compressed logits")
        for metric in ("source_M", "exec_M", "placebo_M", "per_token_M", "q_mixed", "mixed_logmass"):
            if metric in r:
                values[key][metric, side] = r[metric]
    return _paired(values, count)


def _update(path, row, design):
    post = read(path)
    require(post["status"] == "COMPLETE" and post["identity"]["row"] == row
            and post["identity"]["design_sha256"] == design and len(post["groups"]) == 16,
            "Wrong E1 update receipt")
    result = {k: post[k] for k in ("changed_rate", "changed_rate_x_conflict", "informative_x_groups", "replay")}
    result["parameter_update_norm"] = post["update"]["parameter_update_norm"]
    for k in ("gradient_norm_before_clip", "gradient_norm_after_clip"):
        result[k] = post["update"]["numerics"][k]
    for k in ("d_target", "d_csource", "d_authsource"):
        result[k] = sum(g[k] for g in post["groups"] if g[k] is not None)
    return result


def _effects(branches):
    if "PRE" in branches:
        for b, panel in branches.items():
            if b != "PRE":
                yield f"{b}-PRE", _combine([panel, branches["PRE"]], [1., -1.])
    if "TRUE" in branches:
        for b in ("C_OFF", "X_OFF", "BOTH_OFF", "ALL_ZERO"):
            if b in branches:
                yield f"TRUE-{b}", _combine([branches["TRUE"], branches[b]], [1., -1.])
        if all(f"PX{i}" in branches for i in range(8)):
            px = [branches[f"PX{i}"] for i in range(8)]
            yield "TRUE-mean_PX", _combine([branches["TRUE"], *px], [1., *([-1/8] * 8)])


def _summaries(data, metadata, e1):
    rows, contrasts = [], []
    aggregate = defaultdict(dict)
    for (task, parent, arm, step, panel), branches in data.items():
        aggregate[task, arm, step, panel][parent] = branches
    for (task, arm, step, panel), by_parent in aggregate.items():
        if set(by_parent) == {"b0", "b1"}:
            common = sorted(by_parent["b0"].keys() & by_parent["b1"].keys())
            by_parent["equal"] = {b: _combine([by_parent[p][b] for p in ("b0", "b1")], [.5, .5]) for b in common}
        for parent, branches in by_parent.items():
            label = dict(task=task, parent=parent, arm=arm, step=step, panel=panel)
            for branch, values in branches.items():
                extra = metadata.get((task, parent, arm, step, panel, branch), {})
                rows.extend(_estimate(values, dict(label, branch=branch, **extra)))
            if e1:
                for name, values in _effects(branches):
                    contrasts.extend(_estimate(values, dict(label, contrast=name)))
    return rows, contrasts


def _free(row, policy, expected, seen, design):
    from .behavior import collect
    from .evaluate import folder

    records, _ = collect(row, expected, seen, design)
    if records is None:
        return None
    data = defaultdict(dict)
    for key, views in records.items():
        for (side, draw), r in views.items():
            require(draw == 0 and r["policy_sha256"] == policy and r["authority"] == side,
                    "Unpaired E1_FREE record")
            data[key]["target", side] = r["target"]
            for source in ("C", "X", "MIXED", "OTHER", "INVALID"):
                data[key]["rate_" + source, side] = int(r["source"] == source)
    return _paired(data, 16), str(folder(row, 0) / "RECEIPT.json")


def summarize():
    """Include only complete states. Missing probes and unfinished forks are explicitly listed."""
    from .behavior import contract

    design = sha(RUN / "DESIGN_FREEZE.json")
    data0, data1, metadata = defaultdict(dict), defaultdict(dict), {}
    missing = defaultdict(list)
    counts = Counter()
    for row in records("e0"):
        task, parent, arm, step = row["task"], row["parent"], row["arm"], int(row["step"])
        tag = f"{task}_{parent}_{arm}_{step:02d}"
        path = ROOT / "e0" / tag / "PROBE.json"
        if not path.exists():
            missing["e0"].append(tag)
            continue
        key = task, parent, arm, step, "E0"
        data0[key][""] = _teacher(path, row, design)
        metadata[(*key, "")] = dict(tag=tag, receipt=str(path))
        counts["e0"] += 1

    free_rows = {r["arm"]: r for r in records("evaluation") if r["panel"] == "E1_FREE"}
    require(len(free_rows) == 168, "Incomplete E1_FREE allocation")
    expected = {task: contract(task, "E1_FREE") for task in ("A", "B")}
    seen = {}
    for row in records("e1"):
        task, parent, step = row["task"], row["parent"], int(row["pre"])
        tag, branch = row["tag"], row["branch"]
        path = ROOT / "e1" / tag
        probe = path / "PROBE.json"
        extra = {}
        if branch != "PRE":
            if not (path / "RECEIPT.json").exists():
                missing["update"].append(tag)
                missing["e1"].append(tag)
                missing["free"].append(tag)
                continue
            extra = _update(path / "RECEIPT.json", row, design)
            policy = read(path / "RECEIPT.json")["policy_sha256"]
            counts["update"] += 1
        else:
            from .common import OLD, TASKS
            policy = read(OLD / "paths" / TASKS[task] / parent / "r1/M50" / f"step-{step:03d}/COMMIT.json")["policy_sha256"]
        if probe.exists():
            key = task, parent, "M50", step, "E1"
            data1[key][branch] = _teacher(probe, row, design)
            require(read(probe)["identity"]["policy_sha256"] == policy, "Probe changed parent state")
            metadata[(*key, branch)] = dict(tag=tag, receipt=str(probe), **extra)
            counts["e1"] += 1
        else:
            missing["e1"].append(tag)
        free = _free(free_rows[tag], policy, expected[task], seen, design)
        if free is not None:
            key = task, parent, "M50", step, "E1_FREE"
            data1[key][branch] = free[0]
            metadata[(*key, branch)] = dict(tag=tag, receipt=free[1], **extra)
            counts["free"] += 1
        else:
            missing["free"].append(tag)

    e0, _ = _summaries(data0, metadata, False)
    e1, effects = _summaries(data1, metadata, True)
    for name, rows in (("e0_probes.csv", e0), ("e1_branches.csv", e1), ("e1_contrasts.csv", effects)):
        _write(name, rows)
    totals = dict(e0=66, e1=168, update=156, free=168)
    done = {k: counts[k] for k in totals}
    status = dict(complete=done == totals, done=done, planned=totals, missing=missing,
                  bootstrap_seed=2026120791, bootstrap_draws=10000, e1_step="pre-update M50 anchor")
    save(OUT / "MECHANISM_STATUS.json", status)
    return done
