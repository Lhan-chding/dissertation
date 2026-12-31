"""CPU replay of four committed training updates and their paired DEV answers."""

from __future__ import annotations

import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

from sr_rule_mechanism.runtime.training import (
    load_json,
    object_sha,
    read_rows,
    require,
    sha,
    write_json,
)

from . import pilot_run as pilot
from . import step4
from .dev96 import evidence
from .scoring import _native

OUT = Path("dev96/train_audit")


def check_kit():
    """Pin the CPU scorer and consumed files only. No MAIN or probe reads."""
    manifest = step4.KIT / "SHA256SUMS"
    require(__debug__ and sha(manifest) == pilot.KIT_DIGEST, "Changed kit")
    files = {
        name.removeprefix("./"): h
        for h, name in (line.split() for line in manifest.read_text().splitlines())
    }
    for name in (
        "bridge.py",
        "edges.py",
        "signals.py",
        "build.py",
        "data/train.jsonl",
        "data/dev.jsonl",
    ):
        require(sha(step4.KIT / name) == files[name], f"Changed {name}")
    import bridge
    import edges

    for mod in (bridge, edges):
        require(Path(mod.__file__).resolve().parent == step4.KIT, "Use the v2 training kit")


def kl_mean(current, reference):
    """Scalar float64 check of the logged FP32 sequence mean."""
    require(len(current) == len(reference) > 0, "Missing KL tokens")
    delta = (r - c for r, c in zip(reference, current, strict=True))
    value = math.fsum(math.expm1(d) - d for d in delta) / len(current)
    require(math.isfinite(value), "Nonfinite KL")
    return value


def verify_draw(saved, score, raw, trace):
    for col in ("adv_used", "adv_raw"):
        require(math.isclose(saved[col], score[col], abs_tol=1e-12), "Changed advantage")
    adjusted = dict(score, adv_used=saved["adv_used"], adv_raw=saved["adv_raw"])
    require(adjusted == saved, f"Changed score {score['request_id']}")
    require(
        trace["row_id"] == score["request_id"]
        and trace["qid"] == score["root_id"]
        and trace["tokens"] == raw["tokens"]
        and trace["sampler_logprobs"] == raw["sampler_logprobs"]
        and len(trace["train_logprobs"]) == len(raw["tokens"])
        and trace["advantage"] == saved["adv_used"]
        and trace["policy_keep"] == saved["policy_keep"]
        and trace["kl_keep"] == saved["kl_keep"] == 1,
        "Loss trace mismatch",
    )
    return kl_mean(trace["train_logprobs"], trace["reference_logprobs"])


def reason(score):
    """Keep each native projection intact. S and B are separate diagnostics."""
    if not score["json_valid"]:
        return "invalid_json"
    if not score["target"]:
        return "binding_miss"
    if score["J_eval"]:
        return "reward" if score["J_train"] else "eval_only"
    if not score["A"]:
        return "answer"
    reasons = set()
    for p in score["projections"].values():
        if not p["V"]:
            reasons.add("protocol")
        elif not p["certificate_grammar"]:
            reasons.add(p.get("certificate_reason") or "certificate_grammar")
        else:
            if not p["certificate_sufficient"]:
                reasons.add("missing_cells")
            if not p["certificate_truth"]:
                reasons.add("wrong_cells")
    return "+".join(sorted(reasons)) or "unknown"


def detail(row, score):
    # The original exact text and full projection records remain in score.
    obj = json.loads(score["full_text"], parse_float=str) if score["json_valid"] else {}
    parser, _ = _native(step4.BUNDLE_PATH)
    details = evidence(
        row, score["full_text"], parser, score["finish_reason"] in ("balanced", "eos")
    )
    return dict(
        score,
        diagnostic=reason(score),
        evidence=obj.get("evidence"),
        raw_bindings=obj.get("bindings"),
        **details,
        requested=row["private"]["query"],
        vectors=row["private"]["vectors"],
    )


def group(row, scores, arm):
    import edges

    keep = row["policy_keep"][arm]
    j = sum(s["J_train"] for s in scores)
    hits = sum(s["target"] for s in scores)
    f = 8 * sum(s["target"] * s["J_train"] for s in scores) - hits * j
    require(len(scores) == 8 and all(s["F"] == f for s in scores), "Changed F")
    active = bool(keep and 0 < j < 8)
    contrasts = edges.group_counts(row, scores, keep)
    return dict(
        arm=arm,
        step=row["step"],
        slot=row["slot"],
        key=row["key"],
        root_id=row["root_id"],
        authority=row["authority"],
        order=row["order"],
        variant=row["variant"],
        policy_keep=keep,
        kl_keep=row["kl_keep"],
        J_train=j,
        hits=hits,
        F=f,
        active=active,
        active_positive=active and f > 0,
        sources=Counter(s["source"] for s in scores),
        diagnostics=Counter(reason(s) for s in scores),
        edges={k: edges.finish(c) for k, c in contrasts.items()},
    )


def coverage(groups):
    # A positive F against all misses need not involve the named rival at all.
    totals = defaultdict(Counter)
    for g in groups:
        for rival, c in g["edges"].items():
            edge = g["authority"] + "->" + rival
            totals[g["arm"]][edge + "/open"] += c["open_separable"]
            totals[g["arm"]][edge + "/F_positive"] += int(
                bool(c["open_separable"]) and g["active_positive"]
            )
            totals[g["arm"]][edge + "/both"] += c["active_both"]
            totals[g["arm"]][edge + "/positive_vs_rival"] += c["active_positive"]
    return dict(totals)


def training_step(arm, identity, marker, rows, initial):
    n = marker["step"]
    root = step4.DEST / arm
    directory = root / f"step-{n:03d}"
    previous = marker["previous_commit_sha256"]
    update = load_json(directory / "UPDATE.json")
    policy = update["policy_before_sha256"]
    folder = step4.INITIAL if n == 1 else root / f"rollout-{n:03d}"
    endpoint = (
        initial
        if n == 1
        else dict(identity, phase=f"train-{n}", previous=previous, policies={arm: policy})
    )
    saved = read_rows(directory / "SCORES.jsonl")
    traces = read_rows(directory / "TRACES.jsonl")
    require(len(saved) == len(traces) == 128, "Incomplete step")
    index = load_json(directory / "raw_index.json")
    matched = {(r["root_id"], r["authority"]): r for r in rows if r["variant"] == "D3"}
    groups, draws = [], []
    for row, record in zip(rows, index, strict=True):
        slot = row["slot"]
        raw, rec = pilot.trajectory(folder, "START" if n == 1 else arm, slot, row, endpoint)
        require(record == dict(rec, file=str(folder / rec["file"])), "Broken raw index")
        step4.validate_batch(row, raw, policy, identity["reference"])
        scores = step4.score_batch(
            row, raw, arm, rec, identity["code"], matched.get((row["root_id"], row["authority"]))
        )
        groups.append(group(row, scores, arm))
        for score, sample in zip(scores, raw, strict=True):
            i = len(draws)
            kl = verify_draw(saved[i], score, sample, traces[i])
            draws.append(dict(detail(row, saved[i]), kl_unweighted_cpu=kl))
    kl = math.fsum(d["kl_unweighted_cpu"] for d in draws) / 128
    totals = update["totals"]
    for k, value in (("kl_unweighted", kl), ("kl", 0.02 * kl)):
        require(math.isclose(value, totals[k], rel_tol=1e-6, abs_tol=1e-10), "Changed KL")
    return (
        groups,
        draws,
        dict(
            arm=arm,
            step=n,
            kl_unweighted_cpu=kl,
            kl_unweighted=totals["kl_unweighted"],
            kl=totals["kl"],
        ),
    )


def dev(arm, identity, last, previous):
    rows = read_rows(step4.KIT / "data/dev.jsonl")
    require(len(rows) == 96, "Changed DEV size")
    out = []
    for shard in (0, 1):
        folder = step4.DEST / arm / f"dev-{shard}"
        endpoint = dict(identity, phase=f"dev-{shard}", previous=previous, policies={arm: last})
        for i, (row, saved) in enumerate(
            zip(rows[shard::2], read_rows(folder / "scores.jsonl"), strict=True)
        ):
            raw, rec = pilot.trajectory(folder, arm, i, row, endpoint)
            step4.validate_batch(row, raw, last, identity["reference"])
            require(
                [saved] == step4.score_batch(row, raw, arm, rec, identity["code"]),
                "Changed DEV score",
            )
            out.append(dict(detail(row, saved), panel_index=i * 2 + shard))
    return out


def main():
    os.umask(0o077)
    check_kit()
    reg = load_json(step4.DEST / "registration.json")
    initial = load_json(step4.INITIAL / "identity.json")
    require(
        reg["pilot"]["local_start"] == object_sha(initial) and reg["code"] == sha(step4.__file__),
        "Changed registration",
    )
    plan = step4.plan(step4.KIT)
    groups, draws, kls, evaluations = [], [], [], []
    for arm in step4.ARMS:
        identity = dict(reg, arm=arm, run_id=f"B3-v2/step4/b0/{arm}")
        steps, previous = step4.chain(step4.DEST / arm, identity)
        require(len(steps) == 4, "Missing steps")
        for marker in steps:
            g, d, k = training_step(arm, identity, marker, plan[marker["step"]], initial)
            groups.extend(g)
            draws.extend(d)
            kls.append(k)
        evaluations.extend(dev(arm, identity, steps[-1]["policy_sha256"], previous))
    require(len(groups) == 128 and len(draws) == 1024 and len(evaluations) == 192, "Coverage")
    focus = [
        r
        for r in draws
        if (
            r["arm"] == "BI"
            and r["variant"] == "D3"
            and (
                (r["step"] <= 2 and r["authority"] == "T" and r["F"] > 0)
                or (r["step"] == 3 and r["authority"] == "C")
            )
        )
        or (r["variant"] == "H" and r["authority"] == "R" and not r["target"])
        or (r["authority"] == "C" and r["target"])
    ]
    summary = dict(
        groups=len(groups), draws=len(draws), dev=len(evaluations), edges=coverage(groups), KL=kls
    )
    summary["BI_focus"] = [
        {k: g[k] for k in ("step", "slot", "authority", "J_train", "hits", "F", "order", "sources")}
        for g in groups
        if g["arm"] == "BI" and g["variant"] == "D3" and g["active_positive"]
    ]
    for a in step4.ARMS:
        train = [d for d in draws if d["arm"] == a]
        ev = [d for d in evaluations if d["arm"] == a]
        summary[a] = dict(
            C_errors={
                o: Counter(d["source"] for d in ev if d["authority"] == "C" and d["order"] == o)
                for o in ("RT", "TR")
            },
            C_evidence={
                k: sum(d[k] for d in ev if d["authority"] == "C")
                for k in ("evidence_C_present", "evidence_C_complete")
            },
            dev_hit_bad_evidence_series=Counter(
                str(cell.get("series"))
                for d in ev
                if d["target"] and not d["J_eval"]
                for cell in (d["evidence"] if isinstance(d["evidence"], list) else [])
                if isinstance(cell, dict)
            ),
            T_missed=sorted(
                d["panel_index"] for d in ev if d["authority"] == "T" and not d["target"]
            ),
            C_train_hits=[
                (d["step"], d["slot"], d["draw"], d["variant"], d["order"], d["J_train"])
                for d in train
                if d["authority"] == "C" and d["target"]
            ],
            H_R_misses=[
                (d["step"], d["slot"], d["draw"], d["diagnostic"])
                for d in train
                if d["variant"] == "H" and d["authority"] == "R" and not d["target"]
            ],
            train_hit_no_reward=Counter(
                d["diagnostic"] for d in train if d["target"] and not d["J_train"]
            ),
            dev_hit_no_reward=Counter(
                d["diagnostic"] for d in ev if d["target"] and not d["J_eval"]
            ),
        )
    OUT.mkdir(exist_ok=True, parents=True)
    for name, items in (
        ("groups", groups),
        ("draws", draws),
        ("focus", focus),
        ("dev", evaluations),
    ):
        step4.stable_rows(OUT / f"{name}.jsonl", items)
    path = OUT / "summary.json"
    if not path.exists():
        write_json(path, summary)
    require(load_json(path) == json.loads(json.dumps(summary)), "Stale replay")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
