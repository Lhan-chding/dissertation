"""Audit paired DEV probe coverage and report local marginal effects, in nats."""

import csv
import math
from collections import Counter
from statistics import mean, median

from sr_rule_generalization.diagnosis.support import GEMMA, OUT
from sr_rule_generalization.v4.paired import load, need, table


def metrics(panel, j):
    need(
        len(panel) == 64 and all(len(r) == 2 and all(map(math.isfinite, r)) for r in panel),
        "probe panel",
    )
    c = [r[j] for r in panel[::2]]
    x = [-r[j] for r in panel[1::2]]
    pairs = list(zip(c, x, strict=True))
    return dict(
        chart=mean(c),
        report=mean(x),
        gap=mean(a + b for a, b in pairs),
        bias=mean((a - b) / 2 for a, b in pairs),
        chart_hits=sum(a > 0 for a in c),
        report_hits=sum(b > 0 for b in x),
        both=sum(a > 0 and b > 0 for a, b in pairs),
    )


def contrast(a, b, j):
    u, v = metrics(a, j), metrics(b, j)
    effects = {k: u[k] - v[k] for k in u}
    diff = [x[j] - y[j] for x, y in zip(a, b, strict=True)]
    roots = [x - y for x, y in zip(diff[::2], diff[1::2], strict=True)]
    return dict(
        **effects,
        pos_roots=sum(d > 0 for d in roots),
        neg_roots=sum(d < 0 for d in roots),
        median_root=median(roots),
    )


def expected(groups):
    keys = {"full"}
    for g in groups:
        if int(g["active"]):
            keys.update((g["side"], "drop" + g["slot"]))
        if int(g["direct"]):
            keys.add("boost" + g["slot"])
    return keys


def calculations(out):
    with (out / "support.csv").open() as f:
        gs = [g for g in csv.DictReader(f) if g["arm"] == "M50"]
    need(len(gs) == 384 and len({r["key"] for r in gs}) == 384, "M50 groups")
    src = out / "output"
    ref = load(GEMMA / "registration.json")["reference"]
    before = load(src / "start.json")
    single = load(src / "single.json")
    need(
        before["policy"] == ref
        and single["policy"] == load(GEMMA / "MZERO_C/steps/24/UPDATE.json")["policy_sha256"],
        "endpoints",
    )
    history = [before["scores"]]
    results = []
    for n in range(1, 25):
        d = load(src / f"{n:02}.json")
        u = load(GEMMA / f"M50/steps/{n:02}/UPDATE.json")
        need(
            d["step"] == n
            and d["policy"] == u["policy_sha256"]
            and u["policy_before_sha256"] == ref,
            "policy chain",
        )
        ref = d["policy"]
        panel = d["panels"]
        groups = [r for r in gs if int(r["step"]) == n]
        need(len(groups) == 16 and set(panel) == expected(groups), "branch coverage")
        full = panel["full"]
        history.append(full)
        for j, field in enumerate(("first", "digits")):
            for side in "CX":
                removed = panel.get(side, full)
                results.append(
                    dict(
                        step=n,
                        key=side,
                        field=field,
                        side=side,
                        kind="side",
                        label="all",
                        clean="",
                        **contrast(full, removed, j),
                    )
                )
            for r in groups:
                if not int(r["active"]):
                    continue
                drop = panel["drop" + r["slot"]]
                if sum(g["side"] == r["side"] and int(g["active"]) for g in groups) == 1:
                    need(drop == panel[r["side"]], "identical intervention mismatch")
                for mode in ["drop", "boost"] if int(r["direct"]) else ["drop"]:
                    a, b = (full, drop) if mode == "drop" else (panel["boost" + r["slot"]], full)
                    results.append(
                        dict(
                            step=n,
                            key=r["key"],
                            field=field,
                            side=r["side"],
                            kind=mode,
                            label=r["label"],
                            clean=r["clean"],
                            **contrast(a, b, j),
                        )
                    )
    need(Counter(r["kind"] for r in results) == dict(side=96, drop=132, boost=8), "effects")
    pilot = load(GEMMA.parents[1] / "sr_rule_gemma_step_20261230/preference/result.json")
    for i, p in enumerate(("pre", "post")):
        old = [[r[p][k] for k in ("first", "digits")] for r in pilot["rows"]]
        need(old == history[i], "G4U prefix or endpoint mismatch")
    trajectory = [
        dict(arm="M50" if i else "START", step=i, field=f, **metrics(p, j))
        for i, p in enumerate(history)
        for j, f in enumerate(("first", "digits"))
    ]
    trajectory.extend(
        dict(arm="MZERO_C", step=24, field=f, **metrics(single["scores"], j))
        for j, f in enumerate(("first", "digits"))
    )
    return results, trajectory


def summary(results):
    def sets(r):
        if r["kind"] == "side":
            return ["side_" + r["side"]]
        if r["kind"] == "boost":
            return ["boost"]
        labels = [r["label"], r["label"] + "_" + r["side"]]
        if r["label"] in ("partial", "other"):
            labels += ["positive_indirect"]
        if r["label"] == "direct":
            labels += ["direct_clean" + r["clean"]]
        return labels

    for f in ("first", "digits"):
        selected = [r for r in results if r["field"] == f]
        for name in sorted({k for r in selected for k in sets(r)}):
            group = [r for r in selected if name in sets(r)]
            yield dict(
                field=f,
                subset=name,
                n=len(group),
                **{k: mean(r[k] for r in group) for k in ("chart", "report", "gap", "bias")},
                median_gap=median(r["gap"] for r in group),
                gap_up=sum(r["gap"] > 0 for r in group),
                gap_down=sum(r["gap"] < 0 for r in group),
                both_up=sum(r["chart"] > 0 and r["report"] > 0 for r in group),
                tradeoff=sum(r["chart"] * r["report"] < 0 for r in group),
                paired_gains=sum(r["both"] > 0 for r in group),
                paired_losses=sum(r["both"] < 0 for r in group),
            )


if __name__ == "__main__":
    effects, trajectory = calculations(OUT)
    table(OUT / "effects.csv", effects)
    table(OUT / "trajectory.csv", trajectory)
    table(OUT / "summary.csv", list(summary(effects)))
