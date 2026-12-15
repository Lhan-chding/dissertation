"""Score complete, frozen behavior endpoints from compact, receipt-bound evaluation indexes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np

from . import panels
from .common import CAMPAIGN, PLAN, RUN, read, records, require, save, sha
from .evaluate import folder

SEED, N_BOOT = 2026120791, 10_000
CLASSES = ("C", "X", "OTHER", "MIXED", "INVALID")
ID = ("task", "parent", "arm", "step", "panel")
DRAW = [
    "panel",
    "task",
    "parent",
    "arm",
    "step",
    "root_id",
    "stratum",
    "authority",
    "draw",
    "request_id",
    "input_sha256",
    "draw_seed",
    "target",
    "source",
    "view",
    "evidence_source",
    "S",
    "B",
    "A",
    "V",
    "certificate_truth",
    "certificate_sufficient",
    "J_eval",
    "finish_reason",
    "reason",
    "policy_sha256",
    "case_sha256",
    "cache_key",
    "reused",
    "path",
    "line",
]
MAIN_METRICS = ("Q_ind", "Q_pair", "Q_SBA", "pC", "pX", "q_C", "q_X", "x_C", "x_X", "Bias", "Sens")
EFFECT_FIELDS = [
    "task",
    "name",
    "parent",
    "point_pp",
    "lo95_pp",
    "hi95_pp",
    "lo99_pp",
    "hi99_pp",
    "n_roots",
    "n_boot",
    "seed",
]


def endpoint(row):
    return dict(
        task=row["task"],
        parent=row["parent"],
        arm=row["arm"],
        step=int(row["step"]),
        panel=row["panel"],
    )


def contract(task, panel):
    baseline = {}
    for r in panels.requests(RUN, task, panel):
        key = r["root_id"], r["view"], r["draw"]
        require(key not in baseline, "Duplicate frozen draw")
        baseline[key] = (r["stratum"], r["authority"], r["seed"], r.get("north"), r.get("code"))
    return baseline


def collect(row, expected, inputs, design):
    """A missing shard blocks its whole endpoint. Never truncate a denominator."""
    meta = endpoint(row)
    n = 4 if row["panel"] == "MAIN2" else 1
    paths = [folder(row, shard) for shard in range(n)]
    missing = [
        str(path.relative_to(RUN)) for path in paths if not (path / "RECEIPT.json").is_file()
    ]
    if missing:
        return None, dict(meta, status="incomplete", missing=missing)
    got, identities = {}, set()
    reused = 0
    for i, path in enumerate(paths):
        rec = read(path / "RECEIPT.json")
        require(rec["status"] == "COMPLETE", "Missing evaluation success receipt")
        bound = rec["endpoint"]
        require(
            all(
                bound[k] == v
                for k, v in dict(meta, shard=i, shards=n, design_sha256=design).items()
            ),
            f"Endpoint identity changed {path}",
        )
        identities.add(
            tuple(
                bound[k]
                for k in ("policy_sha256", "reference_sha256", "state_binding", "code_sha256")
            )
        )
        blob = (path / "scores.jsonl").read_bytes()
        require(hashlib.sha256(blob).hexdigest() == rec["scores_sha256"], f"Changed scores {path}")
        total = cached = 0
        for line in blob.splitlines():
            r = json.loads(line)
            key = root, view, draw = r["root_id"], r["view"], r["draw"]
            require(
                key in expected
                and key not in got
                and expected[key]
                == (r["stratum"], r["authority"], r["draw_seed"], r.get("north"), r.get("code")),
                "Wrong frozen draw",
            )
            rid = "/".join(
                map(
                    str,
                    (
                        CAMPAIGN,
                        meta["panel"],
                        meta["task"],
                        meta["parent"],
                        meta["arm"],
                        meta["step"],
                        root,
                        view,
                        r["authority"],
                        draw,
                    ),
                )
            )
            require(
                r["request_id"] == rid
                and all(r[k] == v for k, v in meta.items())
                and r["policy_sha256"] == bound["policy_sha256"],
                "Wrong request identity",
            )
            require(
                r["source"] in CLASSES
                and r["target"] == int(r["source"] == r["authority"])
                and r["target"] == r["c_strict"],
                "Source disagrees with strict target",
            )
            if meta["panel"] != "MAP_ONLY":
                require(
                    r["target"] == int(r["S" if meta["task"] == "A" else "B"] == 1),
                    "Wrong target field",
                )
            pair = r["input_sha256"], r["case_sha256"]
            require(
                inputs.setdefault((meta["task"], meta["panel"], root, view), pair) == pair,
                "Unpaired input",
            )
            require(
                r["attempt"] in rec["attempts"] and Path(r["attempt"]).name == r["attempt"],
                "Unknown attempt",
            )
            r["path"] = str((path / r["attempt"]).relative_to(RUN))
            got[key] = r
            total += 1
            cached += int(r["reused"])
        require(
            total == rec["count"] == int(row["answers"]) // n
            and rec["n_reused"] == cached
            and rec["n_generated"] == total - cached,
            "Incomplete accounting",
        )
        reused += cached
    require(len(identities) == 1 and got.keys() == expected.keys(), "Mixed states or missing draws")
    result = defaultdict(dict)
    for (root, view, draw), r in got.items():
        result[r["stratum"], root][view, draw] = r
    require(len(result) == int(row["roots"]), "Missing root")
    return result, dict(
        meta, status="complete", n=len(got), reused=reused, generated=len(got) - reused
    )


def mean(xs):
    return sum(xs) / len(xs)


def source_metrics(c, x, field="source"):
    values = {}
    for side, rows in [("C", c), ("X", x)]:
        counts = Counter(r[field] for r in rows)
        require(set(counts) <= set(CLASSES), "Unregistered source")
        values.update({f"p_{s}_given_{side}": counts[s] / len(rows) for s in CLASSES})
        values[f"q_{side}"] = counts["C"] / len(rows)
        values[f"x_{side}"] = counts["X"] / len(rows)
        values[f"r_{side}"] = 1 - values[f"q_{side}"] - values[f"x_{side}"]
    mc, mx = (values[f"q_{s}"] - values[f"x_{s}"] for s in "CX")
    return dict(
        values,
        Bias=(mc + mx) / 2,
        Sens=(mc - mx) / 2,
        q_diff=values["q_C"] - values["q_X"],
        hit_diff=values["q_C"] - values["x_X"],
        balanced_transform=values["q_C"] + values["x_X"] - 1,
    )


def canonical_metrics(task, root, draws):
    c, x = ([root[s, d] for d in range(draws)] for s in "CX")
    a, b = (mean([r["target"] for r in side]) for side in (c, x))
    pair = mean([u["target"] * v["target"] for u, v in zip(c, x, strict=True)])
    vals = dict(
        pC=a,
        pX=b,
        Q_pair=pair,
        both=pair,
        only_C=a - pair,
        only_X=b - pair,
        neither=1 - a - b + pair,
        **source_metrics(c, x),
    )
    for side, group in [("C", c), ("X", x)]:
        for k in ("S", "B", "A", "V", "J_eval", "certificate_truth", "certificate_sufficient"):
            vals[f"{k}_{side}"] = mean([int(r.get(k) == 1) for r in group])
        vals[f"SBA_{side}"] = mean([int(all(r[k] == 1 for k in "SBA")) for r in group])
        vals[f"unknown_{side}"] = mean([int(not r["c_known"]) for r in group])
    if draws == 4:
        vals.update(Q_ind=a * b, Q_SBA=vals["SBA_C"] * vals["SBA_X"])
    if task == "A":
        vals.update(
            {"evidence_" + k: v for k, v in source_metrics(c, x, "evidence_source").items()}
        )
    return vals


def alias_metrics(root, direct):
    """Compare within matched draws. Invalid pairs never count as stable or changed answers."""
    all_metrics = []
    for d in range(2 if direct else 1):
        cells = [r for (view, i), r in root.items() if i == d and view not in ("C", "X")]
        require(len(cells) == len({(r["north"], r["code"]) for r in cells}) == 4, "Alias factorial")
        vals = dict(
            all_four=int(all(r["target"] for r in cells)),
            invalid=mean([r["source"] == "INVALID" for r in cells]),
        )
        for s in "CX":
            rate = mean([r["target"] for r in cells if r["authority"] == s])
            vals[f"alias_{s}"] = rate
            if direct:
                vals[f"direct_{s}"] = root[s, d]["target"]
                vals[f"alias_minus_direct_{s}"] = rate - vals[f"direct_{s}"]
        pairs = defaultdict(list)
        for a, b in combinations(cells, 2):
            code, mapping = a["code"] != b["code"], a["north"] != b["north"]
            kind = "double" if code and mapping else "request" if code else "mapping"
            stable = kind == "double"
            require(stable == (a["authority"] == b["authority"]), "Alias oracle")
            known = all(r["observed"] is not None and r["source"] != "INVALID" for r in [a, b])
            pairs[kind + "_correct"].append(a["target"] * b["target"])
            pairs[kind + "_consistent"].append(
                int(known and (a["observed"] == b["observed"]) == stable)
            )
            pairs[kind + "_known"].append(int(known))
        vals.update({k: mean(v) for k, v in pairs.items()})
        all_metrics.append(vals)
    return {k: mean([r[k] for r in all_metrics]) for k in all_metrics[0]}


def bridge_metrics(root):
    result = {}
    for side in "CX":
        for word in ("NEW", "OLD"):
            rows = [root[word + "_" + side, d] for d in range(2)]
            for metric, sample in {
                "S": [r["target"] for r in rows],
                "induced": [r["evidence_source"] == side for r in rows],
                "unknown": [not r["c_known"] for r in rows],
                "induced_unknown": [r["evidence_source"] == "INVALID" for r in rows],
                "legacy_S": [r["legacy"]["S_hit"] for r in rows],
                "legacy_unknown": [not r["legacy"]["S_known"] for r in rows],
                "scorer_mismatch": [r["legacy"]["S_hit"] != r["target"] for r in rows],
            }.items():
                result[f"{word}_{side}_{metric}"] = mean(sample)
    for k, v in list(result.items()):
        if k.startswith("NEW_"):
            result["delta_" + k[4:]] = v - result["OLD_" + k[4:]]
    return result


@lru_cache(maxsize=8)
def bootstrap(size):
    """Identical PCG64 order to the reference paired.py, adapted to each balanced panel."""
    require(size % 4 == 0 and size > 0, "Unsupported root count")
    n = size // 4
    rng = np.random.Generator(np.random.PCG64(SEED))
    counts = np.zeros((N_BOOT, size), dtype=np.float64)
    for i in range(4):
        picks = rng.integers(0, n, size=(N_BOOT, n))
        np.add.at(counts, (np.arange(N_BOOT)[:, None], i * n + picks), 1)
    return counts


def summarize(vectors):
    names = list(vectors)
    matrix = np.stack([vectors[k] for k in names], axis=1)
    n = len(matrix)
    require(np.isfinite(matrix).all(), "Nonfinite metric")
    limits = np.percentile(
        bootstrap(n) @ matrix / n, [2.5, 97.5, 0.5, 99.5], axis=0, method="linear"
    )
    return {
        k: dict(
            point=float(col.mean()),
            **dict(zip(("lo95", "hi95", "lo99", "hi99"), map(float, bounds), strict=True)),
        )
        for k, col, bounds in zip(names, matrix.T, limits.T, strict=True)
    }


def vectors(rows):
    keys = sorted(rows)
    counts = Counter(st for st, _ in keys)
    require(len(counts) == 4 and len(set(counts.values())) == 1, "Unbalanced root strata")
    return {k: np.array([rows[i][k] for i in keys], dtype=float) for k in rows[keys[0]]}


def _csv(path, data, fields=None):
    if not data and not fields:
        return
    with path.open("w", encoding="utf8", newline="") as stream:
        output = csv.DictWriter(stream, fields or list(data[0]), extrasaction="ignore")
        output.writeheader()
        output.writerows(data)


def _writer(stack, path, fields):
    stream = stack.enter_context(path.open("w", encoding="utf8", newline=""))
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    return writer


def _effects(out, main, specs, keys, states, complete):
    """Only attempt contrasts with both parents and every required arm on the identical panel."""
    effects, auxiliary = [], []
    with ExitStack() as stack:
        gains = _writer(
            stack,
            out / "main2_changes.csv",
            [
                "task",
                "name",
                "parent",
                "stratum",
                "root_id",
                "delta_Q_ind",
                "gain",
                "loss",
                "from",
                "to",
            ],
        )
        transitions = Counter()
        for spec in specs:
            task, name, weights = (spec[k] for k in ("task", "name", "weights"))
            if not all((task, p, arm) in main for p in ("b0", "b1") for arm in weights):
                require(not complete, "Missing planned contrast")
                continue
            diff = {}
            for p in ("b0", "b1"):
                diff[p] = {
                    k: sum(w * main[task, p, a][k] for a, w in weights.items())
                    for k in MAIN_METRICS
                }
                if sorted(weights.values()) == [-1, 1]:
                    a, b = sorted(weights, key=weights.get)
                    for i, (st, root) in enumerate(keys[task]):
                        delta = diff[p]["Q_ind"][i]
                        before, after = states[task, p, a][i], states[task, p, b][i]
                        gains.writerow(
                            dict(
                                task=task,
                                name=name,
                                parent=p,
                                stratum=st,
                                root_id=root,
                                delta_Q_ind=delta,
                                gain=max(0, delta),
                                loss=max(0, -delta),
                                **{"from": "|".join(before), "to": "|".join(after)},
                            )
                        )
                        for src, dst in zip(before, after, strict=True):
                            transitions[task, name, p, src, dst] += 1
            diff["avg"] = {k: (diff["b0"][k] + diff["b1"][k]) / 2 for k in MAIN_METRICS}
            for p, vec in diff.items():
                for metric, limits in summarize(vec).items():
                    record = dict(
                        task=task,
                        name=name,
                        parent=p,
                        n_roots=256,
                        n_boot=N_BOOT,
                        seed=SEED,
                        **{k + "_pp": v * 100 for k, v in limits.items()},
                    )
                    auxiliary.append(dict(record, metric=metric))
                    if metric == "Q_ind":
                        effects.append(record)
    _csv(
        out / "main2_transitions.csv",
        [
            dict(
                task=t,
                name=n,
                parent=p,
                before=i,
                after=j,
                count=transitions[t, n, p, i, j],
                denominator=1024,
            )
            for t, n, p in sorted({k[:3] for k in transitions})
            for i in ("00", "01", "10", "11")
            for j in ("00", "01", "10", "11")
        ],
    )
    _csv(out / "main2_effects.csv", auxiliary)
    _csv(out / "main2_contrasts.csv", effects, EFFECT_FIELDS)
    if complete:
        require(len(effects) == 138, "Wrong number of effects")
        env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
        with tempfile.TemporaryDirectory() as temp:
            roots = Path(temp) / "roots.csv"
            ref = Path(temp) / "effects.csv"
            for script, args in [
                ("main2", [out / "main2_scores.csv", roots]),
                ("paired", [roots, PLAN / "config/contrasts.json", ref]),
            ]:
                subprocess.run(
                    [sys.executable, "-B", str(PLAN / "tools" / f"{script}.py"), *map(str, args)],
                    check=True,
                    env=env,
                )
            with ref.open() as f:
                for found, registered in zip(effects, csv.DictReader(f), strict=True):
                    require(
                        all(str(found[k]) == registered[k] for k in ("task", "name", "parent"))
                        and all(
                            abs(found[k] - float(registered[k])) < 1e-10 for k in EFFECT_FIELDS[3:]
                        ),
                        "Reference contrast mismatch",
                    )
    return len(effects)


def dev_series(dev):
    """Reference START and the actual step-8 predecessor. Do not invent missing fixed questions."""
    curves = [
        dict(row, source_arm="START", linked=0)
        for (_, _, arm, _), row in dev.items()
        if arm == "START"
    ]
    windows = []
    for task, p, arm in sorted(
        {(t, p, a.removesuffix("_48")) for t, p, a, s in dev if a != "START"}
    ):
        base = [0, 2, 8, 16, 24] if task == "A" else list(range(0, 25, 2))
        steps = base + ([32, 40, 48] if (task, p, arm + "_48", 32) in dev else [])
        points = {}
        for s in steps:
            source = arm
            if s == 0:
                source = "START"
            elif s <= 8:
                source = {"EARLY": "M50", "MID": "MZERO_L"}.get(arm, arm)
            elif s > 24:
                source = arm + "_48"
            row = dev.get((task, p, source, s))
            if row is None:
                continue
            points[s] = row
            curves.append(dict(row, arm=arm, source_arm=source, linked=int(source != arm)))
        if task == "B" and all(s in points for s in base):
            for metric in ("q_X", "x_X"):
                seq = [points[s][metric] for s in base]
                windows.append(
                    dict(
                        task=task,
                        parent=p,
                        arm=arm,
                        metric=metric,
                        n_roots=32,
                        change_00_08=seq[4] - seq[0],
                        change_08_16=seq[8] - seq[4],
                        change_16_24=seq[12] - seq[8],
                        auc_mean=sum(a + b for a, b in pairwise(seq)) / 24,
                        peak=max(seq),
                        first_peak_step=base[seq.index(max(seq))],
                    )
                )
    return curves, windows


def _bridge_report(out, bridge):
    manifest = read(RUN / "panels/manifest.json")
    lines = [
        "# 历史措辞复核",
        "",
        "两套题池分别保留原上下文。表中为最终选集命中率。新减旧只在同根、同授权、同编号抽样内比较。",
        "证据诱导、未知、旧判分器与两版判分差异见 bridge_results.csv。跨题池差值包含上下文差别。",
        "",
        f"两套输入均保留预填字符 `{manifest['bridge_prefill']}`。",
    ]
    for auth in ("chart", "list"):
        lines.extend(
            [
                "",
                f"- {auth} 旧句为 `{manifest['legacy_authority'][auth]}`",
                f"- {auth} 新句为 `{manifest['current_authority'][auth]}`",
            ]
        )
    lines += [
        "",
        "|模型|题池|授权|旧句 (%)|新句 (%)|差值 (百分点)|",
        "|---|---|---|---:|---:|---:|",
    ]
    lookup = {(r["arm"], r["panel"]): r for r in bridge}
    for arm in ("T1_11031", "T1_11032"):
        for panel in ("BRIDGE_96", "BRIDGE_32"):
            row = lookup.get((arm, panel))
            for side in "CX":
                metrics = (
                    "缺测|缺测|缺测"
                    if row is None
                    else "|".join(
                        f"{100 * row[k + '_' + side + '_S']:.2f}" for k in ("OLD", "NEW", "delta")
                    )
                )
                lines.append(f"|{arm}|{panel}|{side}|{metrics}|")
    (out / "bridge_report.md").write_text("\n".join(lines) + "\n", encoding="utf8")


def _supplement(dev, e1):
    """Contrasts on the original panel, including the eight *paired* PX branches as a mean."""
    rows = []

    def add(task, parent, panel, label, vec):
        for k, interval in summarize(vec).items():
            rows.append(
                dict(
                    task=task,
                    parent=parent,
                    panel=panel,
                    name=label,
                    metric=k,
                    n_roots=len(vec[k]),
                    **interval,
                )
            )

    for p in ("b0", "b1", "avg"):
        for a, b in [("MID", "MZERO_L"), ("EARLY", "M50"), ("MID", "EARLY")]:
            for s in (16, 24):
                x, y = (dev.get(("B", p, arm, s)) for arm in (a, b))
                if x and y:
                    add(
                        "B",
                        p,
                        "DEV",
                        f"{a}-{b}@{s}",
                        {k: x[k] - y[k] for k in ("q_X", "x_X", "pC", "pX", "Q_pair")},
                    )
    for tag, ref in e1.items():
        if not tag.endswith("_TRUE"):
            continue
        anchor = tag.removesuffix("_TRUE")
        t, p = anchor.split("_")[:2]
        for branch in ("C_OFF", "X_OFF", "BOTH_OFF", "ALL_ZERO", "PX_mean"):
            others = [
                e1.get(anchor + "_" + b)
                for b in ([f"PX{i}" for i in range(8)] if branch == "PX_mean" else [branch])
            ]
            if all(others):
                add(
                    t,
                    p,
                    "E1_FREE",
                    anchor + "_TRUE-" + branch,
                    {
                        k: ref[k] - mean([v[k] for v in others])
                        for k in ("q_C", "q_X", "x_C", "x_X", "Bias", "Sens", "Q_pair")
                    },
                )
    return rows


def analyze(out, partial):
    freeze = read(RUN / "DESIGN_FREEZE.json")
    require(
        freeze["inputs"]["panels/manifest.json"] == sha(RUN / "panels/manifest.json")
        and freeze["definitions"]["contrast_file"] == sha(PLAN / "config/contrasts.json"),
        "Design changed",
    )
    design = sha(RUN / "DESIGN_FREEZE.json")
    expected, inputs, main, keys, states, dev, dev_vec, e1, pending = (
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
        {},
    )
    registered = records("evaluation")
    require(
        len({tuple(r[k] for k in ID) for r in registered}) == len(registered) == 690,
        "Unexpected or duplicate evaluation endpoint",
    )
    endpoints, status, intervals, confusion, root_data = defaultdict(list), [], [], [], []
    specs = read(PLAN / "config/contrasts.json")

    def summarize_cell(meta, vec):
        t, p, a, s, panel = (meta[k] for k in ID)
        n = len(next(iter(vec.values())))
        point = dict(meta, n_roots=n, **{k: float(v.mean()) for k, v in vec.items()})
        endpoints[panel].append(point)
        if panel == "DEV":
            dev[t, p, a, s] = point
            dev_vec[t, p, a, s] = vec
        elif panel == "E1_FREE":
            e1[a] = vec
        metrics = [k for k in vec if not k.startswith(("p_", "evidence_p_"))]
        for k, interval in summarize({k: vec[k] for k in metrics}).items():
            intervals.append(dict(meta, metric=k, n_roots=n, n_boot=N_BOOT, seed=SEED, **interval))

    with ExitStack() as stack:
        scores = _writer(stack, out / "main2_scores.csv", DRAW)
        index = _writer(
            stack,
            out / "behavior_index.csv",
            [*DRAW, "north", "code", "first", "generated_tokens", "raw_sha256"],
        )
        for row in registered:
            meta = endpoint(row)
            t, p, a, s, panel = (meta[k] for k in ID)
            if (t, panel) not in expected:
                expected[t, panel] = contract(t, panel)
            groups, report = collect(row, expected[t, panel], inputs, design)
            status.append(report)
            if groups is None:
                continue
            by_root = {}
            counts = Counter()
            for key, group in sorted(groups.items()):
                st, root = key
                for r in group.values():
                    index.writerow(r)
                    if panel == "MAIN2":
                        scores.writerow(r)
                    counts[
                        st, r["view"], r["authority"], r["source"], r.get("evidence_source", "")
                    ] += 1
                if panel.startswith("BRIDGE"):
                    vals = bridge_metrics(group)
                elif panel in ("ALIAS", "MAP_ONLY"):
                    vals = alias_metrics(group, panel == "ALIAS")
                else:
                    vals = canonical_metrics(t, group, int(row["draws"]))
                by_root[key] = vals
                if panel == "MAIN2":
                    root_data.append(dict(meta, root_id=root, stratum=st, **vals))
            for (st, view, side, source, evidence), n in sorted(counts.items()):
                confusion.append(
                    dict(
                        meta,
                        stratum=st,
                        view=view,
                        authority=side,
                        source=source,
                        evidence_source=evidence,
                        count=n,
                    )
                )
            vec = vectors(by_root)
            summarize_cell(meta, vec)
            if panel == "MAIN2":
                require(
                    keys.setdefault(t, sorted(groups)) == sorted(groups), "MAIN2 root alignment"
                )
                main[t, p, a] = vec
                states[t, p, a] = [
                    [
                        str(int(groups[k]["C", d]["target"]))
                        + str(int(groups[k]["X", d]["target"]))
                        for d in range(4)
                    ]
                    for k in sorted(groups)
                ]
            if p in ("b0", "b1") and panel != "E1_FREE":
                pair = pending.setdefault((t, a, s, panel), {})
                require(p not in pair, "Duplicated endpoint")
                pair[p] = vec
                if len(pair) == 2:
                    summarize_cell(
                        dict(meta, parent="avg"),
                        {k: (pair["b0"][k] + pair["b1"][k]) / 2 for k in vec},
                    )
    complete = all(r["status"] == "complete" for r in status)
    require(
        partial or complete,
        "Missing behavior endpoints. Run with --partial for the verified subset.",
    )
    if complete:
        require(
            len(main) == 72 and len(root_data) == 18432 and sum(r["n"] for r in status) == 206720,
            "Behavior budget differs",
        )
    n_effects = _effects(out, main, specs, keys, states, len(main) == 72)
    dev_curves, windows = dev_series(dev)
    conditional = []
    for panel in ("MAIN2", "DEV", "E1_FREE"):
        for record in endpoints[panel]:
            for side in "CX":
                q, x = record["q_" + side], record["x_" + side]
                conditional.append(
                    dict(
                        **{k: record[k] for k in ID},
                        authority=side,
                        coverage=q + x,
                        chart_among_classified=q / (q + x) if q + x else None,
                        alternate_among_classified=x / (q + x) if q + x else None,
                        n_roots=record["n_roots"],
                    )
                )
    for filename, rows in {
        "main2_roots": root_data,
        "main2_endpoints": endpoints["MAIN2"],
        "dev_trajectories": dev_curves,
        "dev_windows": windows,
        "e1_free": endpoints["E1_FREE"],
        "alias_results": endpoints["ALIAS"] + endpoints["MAP_ONLY"],
        "bridge_results": endpoints["BRIDGE_96"] + endpoints["BRIDGE_32"],
        "source_confusion": confusion,
        "source_conditional": conditional,
        "behavior_intervals": intervals,
        "dev_e1_effects": _supplement(dev_vec, e1),
    }.items():
        columns = list(dict.fromkeys(k for row in rows for k in row))
        _csv(out / (filename + ".csv"), rows, columns)
    _bridge_report(out, endpoints["BRIDGE_96"] + endpoints["BRIDGE_32"])
    return dict(
        status="COMPLETE" if complete else "PARTIAL",
        design_sha256=design,
        main2_endpoints=len(main),
        main2_contrasts=n_effects,
        main2_roots=len(root_data),
        complete_endpoints=sum(r["status"] == "complete" for r in status),
        planned_endpoints=len(status),
        answers=sum(r.get("n", 0) for r in status),
        reused=sum(r.get("reused", 0) for r in status),
        generated=sum(r.get("generated", 0) for r in status),
        endpoints=status,
        scope="Completed endpoints only. Intervals condition on these fixed training paths.",
        files={p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--partial", action="store_true", help="Publish only complete cells under analysis/partial"
    )
    args = parser.parse_args()
    out = RUN / "analysis"
    if args.partial:
        out /= "partial"
    out.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=out) as name:
        stage = Path(name)
        result = analyze(stage, args.partial)
        for source in stage.iterdir():
            os.replace(source, out / source.name)
        save(out / "BEHAVIOR.json", result)
    print({k: v for k, v in result.items() if k not in ("files", "endpoints")}, flush=True)


if __name__ == "__main__":
    main()
