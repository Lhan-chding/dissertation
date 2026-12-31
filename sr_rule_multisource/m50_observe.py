"""Summaries for completed arms alone. No imputation or comparison against a paused arm."""

from __future__ import annotations

import argparse
from collections import Counter

from sr_rule_mechanism.runtime.training import load_json, object_sha, read_rows, require

from . import (
    dev96,
    step4,
)
from . import (
    m50_fork as fork,
)
from . import (
    m50_panel as panel,
)
from . import (
    m50_report as report,
)
from . import (
    pilot_run as pilot,
)


def observation(score):
    """The native runtime serializes the truncation flag as a JSON boolean."""
    flag = score["truncated"]
    require(type(flag) in (int, bool) and flag in (0, 1), "Unknown truncation status")
    return dict(score, truncated=int(flag))


def analyze(reg, arm, dev, *, pixels=None):
    folder = panel.OUT / "eval"
    endpoint = fork.endpoint(reg, arm)
    for i in range(4):
        require(load_json(folder / f"{arm}-{i}.json")["run"] == object_sha(endpoint), "Wrong shard")
    draws = []
    for i, r in enumerate(dev):
        raw, rec = pilot.trajectory(folder, arm, i, r, endpoint)
        panel.validate_raw(r, raw, endpoint["policies"][arm], reg["reference"])
        if pixels is not None:
            img = raw[0]["input_routing"]["processed_pixel_sha256"]
            require(pixels.setdefault(r["root_id"], img) == img, "Different pixels")
        (s,) = step4.score_batch(r, raw, arm, rec, reg["trainer"])
        s = observation(s)
        report._check(s, (arm,))
        draws.append(s)
    d = {(s["root_id"], s["order"], s["authority"]): s for s in draws}
    roots = sorted({r for r, o, k in d})
    require(len(d) == 192 and len(roots) == 32, "Bad evaluation")
    byroot = {}
    counts = {}
    for o in ("RT", "TR"):
        counts[o] = {k: report._counts([d[r, o, k] for r in roots], "J_eval") for k in "CRT"}
        byroot[o] = [report._joint({k: d[r, o, k] for k in "CRT"}) for r in roots]
    byroot["both"] = [
        {k: a[k] * b[k] for k in a} for a, b in zip(byroot["RT"], byroot["TR"], strict=True)
    ]
    for o, block in byroot.items():
        counts.setdefault(o, {})["joint"] = {k: sum(t[k] for t in block) for k in block[0]}
    counts["T_moves"] = dict(
        Counter(d[r, "RT", "T"]["source"] + "-" + d[r, "TR", "T"]["source"] for r in roots)
    )
    return counts, byroot, draws


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bi", action="store_true")
    args = ap.parse_args()
    reg = load_json(panel.OUT / "fork.json")
    dev = read_rows(panel.OUT / "dev.jsonl")
    train = read_rows(panel.OUT / "train.jsonl")
    require(reg["panels"] == object_sha([train, dev]), "Changed panel")
    step4.KIT = panel.OUT
    scores, events, draws = analyze(reg, "M50", dev)
    out = panel.OUT / "observed"
    out.mkdir(exist_ok=True)
    dev96.stable(out / "M50.json", scores)
    dev96.stable(out / "M50.jsonl", draws, True)
    print("M50", {o: scores[o]["joint"] for o in events}, scores["T_moves"])
    if not args.bi:
        return
    markers, commit = step4.chain(panel.OUT / "BI", fork.branch(reg, "BI"))
    require(len(markers) == 4 and fork.endpoint(reg, "BI")["previous"] == commit, "Unverified BI")
    results, candidates, bi = analyze(reg, "BI", dev)
    for s, t in zip(draws, bi, strict=True):
        require(
            all(s[k] == t[k] for k in ("key", "seed", "prompt_tensor_hash")), "Unmatched samples"
        )
    paired = {
        o: {k: report._paired([x[k] for x in rows], [x[k] for x in events[o]]) for k in rows[0]}
        for o, rows in candidates.items()
    }
    summary = {}
    groups = []
    for i in range(1, 5):
        path = panel.OUT / "BI" / f"step-{i:03d}"
        vals = read_rows(path / "SCORES.jsonl")
        traces = read_rows(path / "TRACES.jsonl")
        require(len(vals) == len(traces) == 128, "Lost training traces")
        for s, t in zip(vals, traces, strict=True):
            row = train[(i - 1) * 16 + s["slot"]]
            require(
                s["request_id"] == t["row_id"]
                and s["adv_used"] == t["advantage"]
                and s["policy_keep"] == row["policy_keep"]["BI"]
                and s["key"] == row["key"],
                "Wrong mask",
            )
        block = [vals[n : n + 8] for n in range(0, 128, 8)]
        for g in block:
            report._group_key(g)
        groups.extend(block)
        summary[str(i)] = report._window(block)
    for o in ("all", "RT", "TR"):
        summary[o] = report._window([g for g in groups if o == "all" or g[0]["order"] == o])
    dev96.stable(out / "BI.json", results)
    dev96.stable(out / "BI.jsonl", bi, True)
    dev96.stable(out / "BI_vs_M50.json", paired)
    dev96.stable(out / "training.json", summary)
    print("BI", {o: results[o]["joint"] for o in candidates}, results["T_moves"])
    print("BI-M50", paired["both"])


if __name__ == "__main__":
    main()
