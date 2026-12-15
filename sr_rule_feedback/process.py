"""Committed training trajectories. Batch s samples the policy AFTER s-1 updates.

Historical G8s occur once, including prefixes shared by P2/P4. New branches record
their source pointer instead of counting prefix exposures a second time.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sr_rule_mechanism.runtime import data

from .common import BUNDLE, OLD, RUN, SEED, TASKS, read, records, require, save, sha
from .evaluate import classify
from .train import _ordered, _reference, _validate_draw

OUT = RUN / "analysis"
SOURCES = ("C", "X", "MIXED", "OTHER", "INVALID")
LAYERS = {"A": ("evidence", "selected"), "B": ("bindings",)}
SUM_FIELDS = (
    "policy_keep",
    "kl_keep",
    "mixed_J",
    "active_mixed",
    "c_mixed",
    "both_sources",
    "constant_target_mixed_J",
    "J_count",
    "target_count",
    "unknown_count",
    "n_nonzero",
    "sum_abs_A",
    "sum_A2",
    "n_nonzero_raw",
    "sum_abs_A_raw",
    "sum_A2_raw",
    "d_target",
    "d_target_raw",
    "d_csource",
    "d_csource_raw",
    "d_authsource",
    "d_authsource_raw",
    "d_evidence",
    "d_evidence_raw",
    "kl_sum",
    "kl_unweighted_sum",
    "tokens",
)


def variant(group):
    if "variant" in group:
        require(
            group["variant"] in ("D", "E", "P")
            and (group["variant"] == "D") == group["planned_conflict"],
            "variant",
        )
        return group["variant"]
    # Legacy ALIGN and PLACEBO retain the template's planned_conflict flag,
    # although their rendered list actually preserves the target.
    if not group["planned_conflict"] or group["arm"] == "ALIGN":
        return "E"
    return "P" if group["arm"] == "PLACEBO" else "D"


def group_credit(group, stats, labels):
    auth = "C" if group["authority"] == "chart" else "X"
    v = variant(group)
    keep = group.get("policy_keep", int(group["arm"] != "MZERO_L" or auth == "C"))
    kl_keep = group.get("kl_keep", 1)
    require(
        type(keep) is int
        and type(kl_keep) is int
        and keep in (0, 1)
        and kl_keep == int(group["arm"] != "NOXKL" or auth == "C"),
        "mask",
    )
    j, c = stats["J"], stats["c_strict"]
    source = [x["source"] for x in labels]
    evidence = [x["evidence_source"] for x in labels] if group["task"] == "A_TIES" else []
    require(
        [x["target"] for x in labels] == c
        and all((s == "equivalent") == (v != "D") for s in source + evidence),
        "source or target",
    )
    credit = _reference().audit_group(
        j, c, source if v == "D" else None, auth, keep=bool(keep), conflict=v == "D"
    )
    a, used = stats["advantage_nominal"], stats["advantage_effective"]
    require(tuple(a) == credit["A_raw"] and tuple(used) == credit["A"], "logged G8 credit differs")
    ev = {}
    if evidence and v == "D":
        ev = _reference().audit_group(
            j, [int(s == auth) for s in evidence], evidence, auth, keep=bool(keep)
        )
    return dict(
        authority=auth,
        variant=v,
        policy_keep=keep,
        kl_keep=kl_keep,
        J=j,
        c=c,
        c_known=stats["c_known"],
        source=source,
        evidence_source=evidence,
        A_raw=a,
        A_used=used,
        advantage_fp32=stats.get("advantage_fp32"),
        target_count=sum(c),
        unknown_count=8 - sum(stats["c_known"]),
        c_mixed=int(len(set(c)) > 1),
        both_sources=int({"C", "X"} <= set(source)),
        constant_target_mixed_J=int(len(set(c)) == 1 and credit["mixed_J"]),
        n_nonzero_raw=sum(x != 0 for x in a),
        sum_abs_A_raw=math.fsum(map(abs, a)),
        sum_A2_raw=math.fsum(x * x for x in a),
        d_evidence=ev.get("d_target"),
        d_evidence_raw=ev.get("d_target_raw"),
        **{k: val for k, val in credit.items() if k in SUM_FIELDS},
    )


def historical_kl(trace):
    delta = [
        r - c for r, c in zip(trace["reference_logprobs"], trace["train_logprobs"], strict=True)
    ]
    require(len(delta) == len(trace["tokens"]) > 0, "historical KL length")
    return math.fsum(math.expm1(x) - x for x in delta) / len(delta)


def _batch(job):
    spec, step, folder, commit_sha = job
    data.modules(BUNDLE)
    legacy = spec["phase"] == "legacy"
    marker = read(folder / "COMMIT.json")
    require(sha(folder / "COMMIT.json") == commit_sha, "COMMIT changed")

    def load(name):
        body = (folder / name).read_bytes()
        require(
            hashlib.sha256(body).hexdigest() == marker["artifact_sha256"][name], str(folder / name)
        )
        if name.endswith(".jsonl"):
            return [json.loads(line) for line in body.splitlines()]
        return json.loads(body)

    update = load("UPDATE.json")
    require(
        update["step"] == step
        and update["sequence_denominator"] == 128
        and update["policy_after_sha256"] == marker["policy_sha256"],
        "optimizer step",
    )
    cases, raw, scores, stats = _ordered(
        *(load(k + ".jsonl") for k in ("CASES", "RAW", "SCORES", "GROUPS"))
    )
    traces = {r["row_id"]: r for r in load("TRACES.jsonl")} if legacy else {}
    result = []
    for slot, (g, s) in enumerate(zip(cases, stats, strict=True)):
        require(
            (g["step"], g["task"], g["parent"], g["arm"])
            == (step, TASKS[spec["task"]], spec["parent"], spec["arm"])
            and s["request_ids"] == g["request_ids"]
            and s["policy_sha256"] == update["policy_before_sha256"],
            "committed group identity",
        )
        labels, lengths, kl, unweighted, stops = [], [], [], [], []
        for i, rid in enumerate(g["request_ids"]):
            idx = 8 * slot + i
            r, score = raw[idx], scores[idx]
            _validate_draw(g, i, r)
            require(
                all(s[k][i] == score[k] for k in ("J", "c_strict", "c_known"))
                and score["J"] == r["J"]
                and r["policy_sha256"] == s["policy_sha256"],
                rid,
            )
            label = classify(g["private_case"], r["full_text"], r["finish_reason"], score)
            labels.append(label)
            lengths.append(r["completion_token_count"])
            stops.append(r["finish_reason"])
            if legacy:
                trace = traces.pop(rid)
                require(trace["tokens"] == r["tokens"] and trace["qid"] == g["root_id"], rid)
                unweighted.append(historical_kl(trace))
                kl.append(0.02 * unweighted[-1])
            else:
                require(
                    all(score[k] == val for k, val in label.items())
                    and s["source"][i] == label["source"]
                    and s["evidence_source"][i] == label.get("evidence_source"),
                    rid,
                )
                unweighted.append(s["kl_unweighted"][i])
                kl.append(s["kl"][i])
        numerics = update["numerics"]
        result.append(
            dict(
                phase=spec["phase"],
                task=spec["task"],
                parent=g["parent"],
                arm=g["arm"],
                run_id=spec["run_id"],
                step=step,
                updates_before_sample=step - 1,
                slot=slot,
                root_id=g["root_id"],
                group_id=g["group_id"],
                request_ids=g["request_ids"],
                structure=g["structure"],
                direction=g["direction"],
                aggregate=g["aggregate"],
                group_seed=g["group_seed"],
                input_id=g["input_id"],
                case_id=g["case_id"],
                pre_policy_sha256=s["policy_sha256"],
                raw_path=str(folder / "RAW.jsonl"),
                commit_sha256=commit_sha,
                reused=int(s.get("reused", False)),
                finish_reason=stops,
                completion_tokens=lengths,
                tokens=sum(lengths),
                kl=kl,
                kl_unweighted=unweighted,
                kl_sum=math.fsum(kl),
                kl_unweighted_sum=math.fsum(unweighted),
                kl_source="recomputed_trace_fp64" if legacy else "logged_fp32",
                step_gradient_before=numerics["gradient_norm_before_clip"],
                step_gradient_after=numerics["gradient_norm_after_clip"],
                step_update_norm=update.get("parameter_update_norm"),
                step_kl=update["totals"]["kl"],
                **group_credit(g, s, labels),
            )
        )
    require(
        not traces and sum(r["reused"] for r in result) * 8 == update.get("historical_draws", 0),
        "unmatched trace or reuse",
    )
    return result


def source_metrics(c, x):
    """Keep absent sides undefined and all allocated invalid responses in denominators."""
    out = {}
    for auth, counts in (("C", c), ("X", x)):
        n = sum(counts.values())
        require(set(counts).issubset(SOURCES), "only D observations have source rates")
        out["n_" + auth] = n
        out.update({f"{auth}_{s}": counts[s] for s in SOURCES})
        for k, v in (
            ("q", counts["C"]),
            ("x", counts["X"]),
            ("r", n - counts["C"] - counts["X"]),
            ("m", counts["C"] - counts["X"]),
            ("p", counts[auth]),
        ):
            out[k + "_" + auth] = v / n if n else None
        two = counts["C"] + counts["X"]
        out["n_valid_" + auth] = two
        out["q_valid_" + auth] = counts["C"] / two if two else None
    both = bool(out["n_C"] and out["n_X"])
    for k, fn in (
        ("Bias", lambda: (out["m_C"] + out["m_X"]) / 2),
        ("Sens", lambda: (out["m_C"] - out["m_X"]) / 2),
        ("q_gap", lambda: out["q_C"] - out["q_X"]),
        ("hit_gap", lambda: out["p_C"] - out["p_X"]),
        ("balanced_accuracy_transform", lambda: out["p_C"] + out["p_X"] - 1),
    ):
        out[k] = fn() if both else None
    valid = out["n_valid_C"] and out["n_valid_X"]
    out["Bias_valid"] = out["q_valid_C"] + out["q_valid_X"] - 1 if valid else None
    out["Sens_valid"] = out["q_valid_C"] - out["q_valid_X"] if valid else None
    return out


def trajectories(groups, span=1):
    by_batch = defaultdict(list)
    for g in groups:
        start = (g["step"] - 1) // span * span + 1
        for p in (g["parent"], "b0+b1"):
            by_batch[g["task"], p, g["arm"], start].append(g)
    for (task, p, arm, start), batch in sorted(by_batch.items()):
        expected = 16 * span * (2 if p == "b0+b1" else 1)
        if len(batch) != expected:
            continue  # A partial window or missing parent is never imputed.
        d = [g for g in batch if g["variant"] == "D"]
        for exposure, selected in (
            ("all", d),
            ("kept", [g for g in d if g["policy_keep"]]),
            ("nonzero", [g for g in d if g["n_nonzero"]]),
        ):
            for layer in LAYERS[task]:
                field = "evidence_source" if layer == "evidence" else "source"
                counts = {"C": Counter(), "X": Counter()}
                for g in selected:
                    counts[g["authority"]].update(g[field])
                yield dict(
                    task=task,
                    parent=p,
                    arm=arm,
                    step=start,
                    last_step=start + span - 1,
                    updates_before_sample=start - 1,
                    exposure=exposure,
                    layer=layer,
                    **source_metrics(counts["C"], counts["X"]),
                )


def aggregate(groups):
    grouped = defaultdict(list)
    for g in groups:
        grouped[g["task"], g["parent"], g["arm"], g["step"], g["authority"], g["variant"]].append(g)
    for (task, parent, arm, step, auth, variant_), batch in sorted(grouped.items()):
        row = dict(
            task=task,
            parent=parent,
            arm=arm,
            step=step,
            updates_before_sample=step - 1,
            authority=auth,
            variant=variant_,
            groups=len(batch),
            answers=8 * len(batch),
        )
        for name in SUM_FIELDS:
            values = [r[name] for r in batch if r[name] is not None]
            require(len(values) in (0, len(batch)), "mixed denominator " + name)
            row[name + "_total"] = math.fsum(values) if values else None
            row[name + "_per_group"] = math.fsum(values) / len(batch) if values else None
        yield row


def confusion(groups):
    counts = Counter()
    for g in groups:
        if g["variant"] == "D" and g["task"] == "A":
            for a, b in zip(g["evidence_source"], g["source"], strict=True):
                counts[
                    g["parent"],
                    g["arm"],
                    g["step"],
                    g["structure"],
                    g["direction"],
                    g["aggregate"],
                    g["authority"],
                    a,
                    b,
                ] += 1
    fields = (
        "parent",
        "arm",
        "step",
        "structure",
        "direction",
        "aggregate",
        "authority",
        "evidence_source",
        "selected_source",
    )
    for key, n in sorted(counts.items()):
        yield dict(zip(fields, key, strict=True), n=n)


def _directory(task, parent, arm, legacy):
    if legacy:
        return OLD / "paths" / TASKS[task] / parent / "r1" / arm
    return RUN / "paths" / f"{task}_{parent}_{arm}"


def _jobs(spec):
    t, p, arm = spec["task"], spec["parent"], spec["arm"]
    start, last = int(spec["from_step"]), int(spec["last_step"])
    legacy = spec["phase"] == "legacy"
    base = _directory(t, p, arm, legacy)
    previous = None
    if legacy:
        previous = sha(base / "step-000/COMMIT.json")
    elif start and (base / f"step-{start + 1:03d}").exists():
        origin = spec["from_arm"]
        src = _directory(t, p, origin, origin in ("M50", "MZERO_L"))
        previous = sha(src / f"step-{start:03d}/COMMIT.json")
    jobs = []
    freeze = sha((OLD if legacy else RUN) / "DESIGN_FREEZE.json")
    for step in range(start + 1, last + 1):
        folder = base / f"step-{step:03d}"
        if not folder.exists():
            break
        path = folder / "COMMIT.json"
        marker = read(path)
        ident = marker["identity"]
        require(
            marker["step"] == step
            and marker["previous_commit_sha256"] == previous
            and (
                ident["task"],
                ident["parent"],
                ident["arm"],
                ident["train_seed"],
                ident["replicate"],
                ident["design_freeze_sha256"],
            )
            == (TASKS[t], p, arm, SEED, 1, freeze)
            and (legacy or ident["run_id"] == spec["run_id"]),
            f"invalid COMMIT chain {folder}",
        )
        previous = sha(path)
        jobs.append((spec, step, folder, previous))
    return jobs


def _write(name, iterable):
    with tempfile.NamedTemporaryFile("w", encoding="utf8", newline="", dir=OUT, delete=False) as f:
        n = 0
        for row in iterable:
            if not n:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(
                {
                    k: json.dumps(v, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                    if isinstance(v, (list, dict))
                    else v
                    for k, v in row.items()
                }
            )
            n += 1
        f.flush()
        os.fsync(f.fileno())
    path = OUT / (name + ".csv")
    Path(f.name).replace(path)
    return dict(rows=n, sha256=sha(path))


def specs():
    for r in records("endpoints"):
        if r["origin"] == "legacy" and r["arm"] != "START":
            yield dict(
                phase="legacy",
                task=r["task"],
                parent=r["parent"],
                arm=r["arm"],
                run_id=f"{r['task']}_{r['parent']}_{r['arm']}",
                from_step=0,
                from_arm="START",
                last_step=24,
            )
    yield from records("runs")


def cached_groups():
    """The existing compact table is sufficient for batches with the same commit."""
    path = OUT / "group_feedback.csv"
    receipt = OUT / "process_status.json"
    if not receipt.exists() or not path.exists():
        return {}
    info = read(receipt)["files"]["group_feedback"]
    if sha(path) != info["sha256"]:
        return {}
    batches = defaultdict(list)
    strings = set(
        "phase task parent arm run_id root_id group_id structure direction aggregate input_id case_id pre_policy_sha256 raw_path commit_sha256 kl_source authority variant".split()
    )
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            for key, value in row.items():
                if key not in strings:
                    row[key] = json.loads(
                        {"True": "true", "False": "false", "": "null"}.get(value, value)
                    )
            batches[row["commit_sha256"]].append(row)
    require(
        all([r["slot"] for r in a] == list(range(16)) for a in batches.values()), "cached G8 order"
    )
    return batches


def process(workers):
    require(type(workers) is int and workers > 0, "positive CPU worker count")
    paths = list(specs())
    require(len(paths) == 68 and len({r["run_id"] for r in paths}) == 68, "training registry")
    OUT.mkdir(parents=True, exist_ok=True)
    jobs, status = [], []
    for spec in paths:
        chain = _jobs(spec)
        jobs.extend(chain)
        start, last = int(spec["from_step"]), int(spec["last_step"])
        completed = len(chain)
        status.append(
            dict(
                phase=spec["phase"],
                run_id=spec["run_id"],
                task=spec["task"],
                parent=spec["parent"],
                arm=spec["arm"],
                from_arm=spec["from_arm"],
                from_step=start,
                last_step=last,
                updates=completed,
                remaining=last - start - completed,
                status="complete"
                if completed == last - start
                else "partial"
                if completed
                else "pending",
                last_commit_sha256=chain[-1][-1] if chain else None,
            )
        )
    cached = cached_groups()
    pending = [j for j in jobs if j[-1] not in cached]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, batch in enumerate(pool.map(_batch, pending), 1):
            cached[batch[0]["commit_sha256"]] = batch
            if i % 50 == 0:
                print(f"audited {i}/{len(pending)} additional batches", flush=True)
    groups = [g for job in jobs for g in cached[job[-1]]]
    require(
        len({g["group_id"] for g in groups}) == len(jobs) * 16 == len(groups)
        and len({rid for g in groups for rid in g["request_ids"]}) == len(groups) * 8,
        "duplicate trajectory",
    )
    used = Counter(g["run_id"] for g in groups if g["reused"])
    for r in status:
        r.update(logical_answers=128 * r["updates"], reused_answers=8 * used[r["run_id"]])
        r["new_draws"] = 0 if r["phase"] == "legacy" else r["logical_answers"] - r["reused_answers"]
    outputs = {
        k: _write(k, values)
        for k, values in (
            ("runs_completed", status),
            ("group_feedback", groups),
            ("source_by_step", trajectories(groups)),
            ("source_windows", trajectories(groups, 8)),
            ("feedback_by_step", aggregate(groups)),
            ("source_confusion_train", confusion(groups)),
        )
    }
    report = dict(
        complete=all(r["status"] == "complete" for r in status),
        old_steps=sum(r["updates"] for r in status if r["phase"] == "legacy"),
        new_steps=sum(r["updates"] for r in status if r["phase"] != "legacy"),
        planned_new_steps=1216,
        new_draws=sum(r["new_draws"] for r in status),
        reused_draws=sum(r["reused_answers"] for r in status),
        files=outputs,
        scope="Training only. Prefixes are referenced through from_arm and counted once.",
        legacy_limits="Historical G8 KL reconstructed from traces in FP64. "
        "Historical step_update_norm unavailable.",
        conventions="Step fields repeat across groups. "
        "Pooled source rates use actual observation counts. "
        "Only complete parent pairs and complete 8-batch windows are pooled.",
    )
    save(OUT / "process_status.json", report)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    print(json.dumps(process(parser.parse_args().workers), sort_keys=True))
