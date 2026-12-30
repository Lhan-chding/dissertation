"""Verify the paired B run and feed the unmodified v2 audit and analysis programs.

This only consumes complete ledgers. Diagnostics use the model's own operands
and never alter the native target, source, reward or strict exact score.
"""

import argparse
import csv
import json
import math
import subprocess
import sys
from collections import Counter
from itertools import islice
from pathlib import Path
from statistics import mean

from sr_rule_generalization.formal.schedule import ARMS, SAMPLING
from sr_rule_generalization.g4u.readout import endpoint
from sr_rule_generalization.v4.paired import keyed, load, need, rows, sha, table

KIT_SHA = "245ebbbc44a49aac15dd4ec79dec2ee8a785001f6aee32938624eb21bf9e0a65"
G0 = "41295693451537e7ad781d51921edac237d8b37398a8f888c5a3cccdf0802c27"
REFERENCE = "e08c6ff170ff9564642af6b7c289581a2542783b5b066430deeed73e5da399b3"


def validate(plan, v2):
    manifest = v2 / "SHA256SUMS"
    need(sha(manifest) == KIT_SHA, "unknown v2 kit")
    hashes = {line.split()[1]: line.split()[0] for line in manifest.read_text().splitlines()}
    for name in (
        "verify_slots.py",
        "decompose.py",
        "gemma_v2/gemma.py",
        "k_v2/knowledge.py",
        "audit_v2/__init__.py",
        "audit_v2/audit.py",
    ):
        need(sha(v2 / name) == hashes[name], name)
    p = load(plan / "plan.json")
    need(
        p["model"] == "google/gemma-4-E2B-it"
        and p["parent"] == "g0"
        and p["g0_sha256"] == G0
        and p["task"] == "B"
        and p["train_seed"] == "2026120711"
        and not p["legacy"]
        and p["step"] == 24
        and p["draws"] == 2
        and p["roots"] == 128
        and (p["dual"], p["single"]) == ARMS
        and p["interface"] == "G4F"
        and p["script"] == hashes["gemma_v2/gemma.py"],
        "unexpected plan",
    )
    for name in ("targets.jsonl", "train_masks.jsonl", "eval_keys.jsonl", "gate.json"):
        need(sha(plan / name) == p["files"][name], name)
    ts = rows(plan / "targets.jsonl")
    targets = {t["key"]: t for t in ts}
    need(len(ts) == len(targets) == 640, "target coverage")
    return p, targets


def check_raw(item, t, i, policy):
    raw = item["r"]
    train = t["block"] == "TRAIN"
    seed = t["draw_seeds" if train else "seeds"][i]
    need(
        item["model"] == "google/gemma-4-E2B-it"
        and item["g0_sha256"] == G0
        and item["key"] == t["key"]
        and item["draw"] == i
        and str(raw["draw_seed"]) == seed
        and raw["policy_sha256"] == policy
        and raw["reference_sha256"] == REFERENCE
        and raw["prompt"] == raw["model_input"]["prompt"] == t["prompt"]
        and raw["model_input"]["image_sha256"] == t["image_sha256"]
        and raw["assistant_prefill"] == t["assistant_prefill"] == "{"
        and all(raw["sampling_parameters"][k] == v for k, v in SAMPLING.items())
        and raw["generation_status"] == "COMPLETE"
        and not raw["technical_validation_errors"],
        f"raw identity {t['key']}/{i}",
    )
    need(
        str(raw["group_seed"]) == (t["group_seed"] if train else seed)
        and raw["group_row_index"] == (i if train else 0)
        and raw["group_size"] == (8 if train else 1),
        "sampling stream",
    )
    return endpoint(
        item, json.loads(t["prompt"].splitlines()[-2]), t["authority"] + t.get("variant", "D")
    )


def evaluation(item, t, slot, p, arm, policy):
    i = slot["draw"]
    need(
        t["block"] == "MAIN2"
        and slot["draw_seed"] == t["seeds"][i]
        and all(t[k] == slot[k] for k in ("key", "authority", "root_id", "stratum")),
        "eval schedule",
    )
    ep = check_raw(item, t, i, policy)
    r, s = item["r"], item["s"]
    need(all(s[k] in (0, 1, None) for k in "SBA"), "strict fields")
    sba = int(all(s[k] == 1 for k in "SBA"))
    return dict(
        **{k: p[k] for k in ("model", "parent", "train_seed", "task", "g0_sha256")},
        arm=arm,
        step=0 if arm == "START" else 24,
        **slot,
        generation_status=r["generation_status"],
        policy=policy,
        target=ep["c"],
        z={"C": 1, "X": -1}.get(ep["source"], 0),
        sba=sba,
        json_valid=ep["valid"],
        known=ep["known"],
        source=ep["source"],
        J_eval=ep["J_eval"],
        truncated=ep["truncated"],
        operation=t["private_case"]["task"]["query"]["aggregate"],
        answer_denominator=s["answer_denominator"],
        certificate=s["certificate_sufficient"],
        calc=ep["calc"],
        operands=ep["operands"],
        job_id=r["job_id"],
    )


def check_step(folder, arm, step, prior, policy, identity):
    path = folder / "COMMIT.json"
    c = load(path)
    need(
        c["arm"] == arm
        and c["step"] == step
        and c["identity"] == identity
        and c["reference"] == REFERENCE
        and c["previous_commit_sha256"] == prior,
        "step chain",
    )
    for name in ("groups.jsonl", "UPDATE.json", "NUMERICS.json", "TRACES.jsonl", "TIMING.json"):
        need(sha(folder / name) == c["files"][name], name)
    u = load(folder / "UPDATE.json")
    diag = load(folder / "NUMERICS.json")["numerics"]
    need(
        u["policy_before_sha256"] == policy
        and u["policy_sha256"] == c["policy"]
        and u["reference_sha256"] == REFERENCE
        and u["step"] == step
        and u["arm"] == arm
        and u["optimizer_calls"] == u["scheduler_calls"] == 1
        and u["reload_logits_max_abs"] == 0
        and diag["status"] == "FINITE"
        and diag["denominator"] == diag["backward_calls"] == 128
        and diag["kl_nonfinite_tokens"] == 0,
        "optimizer receipt",
    )
    return dict(
        arm=arm,
        step=step,
        commit=sha(path),
        before=policy,
        policy=c["policy"],
        reference=c["reference"],
        base=u["frozen_base_sha256"],
        peak_GiB=c["peak_GiB"],
        seconds=c["seconds"],
        update_norm=u["parameter_update_norm"],
        grad=diag["gradient_norm_before_clip"],
        grad_clipped=diag["gradient_norm_after_clip"],
        max_kl=diag["kl_token_max"],
        optimizer_calls=u["optimizer_calls"],
        scheduler_calls=u["scheduler_calls"],
    )


def check_group(group, items, traces, t, policy):
    k = group["input_key"]
    need(
        len(items) == len(traces) == 8
        and t["block"] == "TRAIN"
        and (group["step"], group["slot"], group["root_id"], group["side"], group["variant"])
        == (t["step"], t["slot"], t["root_id"], t["authority"], t["variant"]),
        "group key",
    )
    values = []
    for i, (item, tr) in enumerate(zip(items, traces, strict=True)):
        ep = check_raw(item, t, i, policy)
        r = item["r"]
        need(
            tr["row_id"] == f"{k}.{i}"
            and tr["slot"] == group["slot"]
            and tr["draw"] == i
            and tr["tokens"] == r["tokens"]
            and tr["sampler_logprobs"] == r["sampler_logprobs"]
            and tr["finish_reason"] == r["finish_reason"]
            and math.isclose(tr["advantage_fp32"], group["A_used"][i], rel_tol=1e-6, abs_tol=1e-7)
            and (group["policy_keep"] or tr["native"] == 0),
            "gradient source",
        )
        values.append(ep)
    j, c = group["J"], group["c"]
    need([e["J"] for e in values] == j and [e["c"] for e in values] == c, "raw score mismatch")
    side = group["side"]
    num = 8 * sum(x * y for x, y in zip(j, c, strict=True)) - sum(j) * sum(c)
    both = {"C", "X"} <= {e["source"] for e in values}
    direct = (
        group["variant"] == "D"
        and both
        and num > 0
        and any(e["source"] == side and e["J"] == e["c"] == 1 for e in values)
        and any(e["source"] in {"C", "X"} and e["source"] != side and not e["J"] for e in values)
    )
    return dict(
        **group,
        both_sources=int(both),
        direct_raw=int(direct),
        direct_kept=int(direct and group["policy_keep"]),
        association_num=num,
        bound_arithmetic_wrong=sum(e["c"] and e["calc"] == "wrong" for e in values),
        invalid=sum(1 - e["valid"] for e in values),
    )


def training(root, arm, targets, step_rows, stream, identity, inputs):
    prior, policy = None, REFERENCE
    with (root / arm / "train.jsonl").open() as f:
        data = (json.loads(line) for line in f)
        for step in range(1, 25):
            folder = root / arm / "steps" / f"{step:02}"
            receipt = check_step(folder, arm, step, prior, policy, identity)
            groups = rows(folder / "groups.jsonl")
            traces = rows(folder / "TRACES.jsonl")
            need(len(groups) == 16 and len(traces) == 128, "step coverage")
            for i, g in enumerate(groups):
                need((g["arm"], g["step"], g["slot"]) == (arm, step, i), "group order")
                group = check_group(
                    g,
                    list(islice(data, 8)),
                    traces[i * 8 : (i + 1) * 8],
                    targets[g["input_key"]],
                    policy,
                )
                print(json.dumps(group, allow_nan=False), file=stream)
            prior, policy = receipt["commit"], receipt["policy"]
            step_rows.append(receipt)
        need(next(data, None) is None, "extra training records")
    path = root / arm / "train.jsonl"
    signature = sha(path)
    need(
        load(path.with_name("trained.json"))
        == dict(policy=policy, arm=arm, step=24, ledger=signature, identity=identity),
        "training receipt",
    )
    inputs[str(path.relative_to(root))] = signature
    return policy


def eval_ledger(root, arm, slots, policy, identity, inputs):
    data = []
    parts = ["START0", "START1"] if arm == "START" else [arm]
    for i, part in enumerate(parts):
        path = root / part / "eval.jsonl"
        sig = sha(path)
        keys = {(s["key"], s["draw"]) for s in slots[i :: len(parts)]}
        need(
            load(path.with_name("done.json"))
            == dict(arm=arm, policy=policy, n=len(keys), records=sig, identity=identity),
            "evaluation receipt",
        )
        draws = keyed(rows(path), len(keys))
        need(draws.keys() == keys, "evaluation shard")
        data.extend(draws.values())
        inputs[str(path.relative_to(root))] = sig
    return keyed(data, 512)


def evaluations(root, p, targets, policies, identity, inputs, out):
    slots = rows(root / "plan/eval_keys.jsonl")
    all_rows = []
    baseline = {}
    need(len(slots) == len({(s["key"], s["draw"]) for s in slots}) == 512, "panel coverage")
    for arm in ("START", *ARMS):
        data = eval_ledger(root, arm, slots, policies[arm], identity, inputs)
        if arm == "START":
            with (out / "START.jsonl").open("x") as f:
                for s in slots:
                    print(json.dumps(data[s["key"], s["draw"]], allow_nan=False), file=f)
        for slot in slots:
            key = slot["key"], slot["draw"]
            item = data[key]
            r = item["r"]
            proof = [
                r[k]
                for k in (
                    "prompt_tensor_hash",
                    "model_snapshot",
                    "sampling_parameters",
                    "group_seed",
                    "group_size",
                    "group_row_index",
                    "max_new_tokens",
                )
            ]
            need(proof == baseline.setdefault(key, proof), "evaluation drift")
            all_rows.append(evaluation(item, targets[key[0]], slot, p, arm, policies[arm]))
    return all_rows


def official(v2, plan, out):
    def run(script, *args):
        subprocess.run([sys.executable, "-E", "-s", "-B", v2 / script, *args], check=True)

    run("verify_slots.py", "G", plan, out / "g_train.jsonl", out / "g_audit.csv")
    run(
        "gemma_v2/gemma.py",
        "analyze",
        "--plan",
        plan,
        "--csv",
        out / "g.csv",
        "--out",
        out / "g_results",
    )
    run("decompose.py", "G", out / "g_results", out / "g_sides.csv")


def paired(later, earlier):
    counts = Counter()
    for post, pre in zip(later, earlier, strict=True):
        need(
            all(post[k] == pre[k] for k in ("key", "draw", "authority", "answer_denominator")),
            "paired rows",
        )
        switch = {post["source"], pre["source"]} == {"C", "X"}
        same = post["operands"] is not None and post["operands"] == pre["operands"]
        counts.update(n=1, source_switch=int(switch), same_operands=int(same))
        for a, b, d in ((post, pre, "gain"), (pre, post, "loss")):
            counts["target_" + d] += a["target"] > b["target"]
            counts["switch_" + d] += switch and a["target"] == 1
            counts["J_eval_" + d] += a["J_eval"] > b["J_eval"]
            counts["same_operands_calc_" + d] += (
                same and a["calc"] == "correct" and b["calc"] == "wrong"
            )
    return counts


def diagnostics(records):
    result = {}
    for arm in ("START", *ARMS):
        data = [r for r in records if r["arm"] == arm]
        panels = {side: [r for r in data if r["authority"] == side] for side in "CX"}
        panels["X_denominator_3"] = [r for r in panels["X"] if r["answer_denominator"] == 3]
        for op in ("sum", "mean"):
            panels[op] = [r for r in data if r["operation"] == op]
        result[arm] = {}
        for name, batch in panels.items():
            result[arm][name] = dict(
                n=len(batch),
                source=Counter(r["source"] for r in batch),
                calc=Counter(r["calc"] for r in batch),
                bound_calc=Counter(r["calc"] for r in batch if r["target"]),
                certificate_sufficient=sum(r["certificate"] == 1 for r in batch),
                **{
                    k: sum(r[k] for r in batch)
                    for k in ("target", "known", "json_valid", "truncated", "sba", "J_eval")
                },
            )
    for a, b in [ARMS, (ARMS[0], "START"), (ARMS[1], "START")]:
        changes = {}
        for side in "CX":
            x, y = (
                [r for r in records if r["arm"] == arm and r["authority"] == side] for arm in (a, b)
            )
            changes[side] = paired(x, y)
        result[a + "_minus_" + b] = changes
    return result


def by_window(out):
    data = rows(out / "g_train.jsonl")
    with (out / "g_audit.csv").open() as f:
        audit = list(csv.DictReader(f))
    for row in audit:
        need(row["partial"] == "0" and row["all_A_used_checked"] == "1", "audit")
        batch = [
            g
            for g in data
            if g["arm"] == row["arm"]
            and g["side"] == row["side"]
            and g["variant"] == row["variant"]
            and int(row["step_min"]) <= g["step"] <= int(row["step_max"])
        ]
        need(len(batch) == int(row["exposed"]), "window coverage")
        row.update(
            {
                k: sum(g[k] for g in batch)
                for k in (
                    "direct_raw",
                    "direct_kept",
                    "both_sources",
                    "bound_arithmetic_wrong",
                    "invalid",
                )
            }
        )
    table(out / "feedback.csv", audit)


def main(root, v2, out):
    plan = root / "plan"
    p, targets = validate(plan, v2)
    identity = load(root / "registration.json")
    inputs = {
        "plan/plan.json": sha(plan / "plan.json"),
        "registration.json": sha(root / "registration.json"),
    }
    need(
        identity["plan"] == inputs["plan/plan.json"]
        and identity["g0"] == G0
        and identity["reference"] == REFERENCE
        and identity["targets"] == p["files"]["targets.jsonl"],
        "registration mismatch",
    )
    out.mkdir(parents=True, exist_ok=False)
    steps = []
    policies = {"START": REFERENCE}
    with (out / "g_train.jsonl").open("x") as f:
        for arm in ARMS:
            policies[arm] = training(root, arm, targets, steps, f, identity, inputs)
    need(len({s["base"] for s in steps}) == 1, "frozen base changed")
    table(out / "steps.csv", steps)
    records = evaluations(root, p, targets, policies, identity, inputs, out)
    table(out / "g.csv", records)
    official(v2, plan, out)
    by_window(out)
    panel = rows(out / "g_results/roots.jsonl")
    strata = []
    for arm in policies:
        for stratum in sorted({r["stratum"] for r in panel}):
            subset = [r for r in panel if r["arm"] == arm and r["stratum"] == stratum]
            need(len(subset) == 32, "stratum")
            strata.append(
                dict(
                    arm=arm,
                    stratum=stratum,
                    n=32,
                    **{
                        k: mean(r[k] for r in subset)
                        for k in (
                            "Q_ind",
                            "Q_pair",
                            "Q_SBA",
                            "pC",
                            "pX",
                            "Bias",
                            "Sens",
                            "other",
                            "valid",
                        )
                    },
                )
            )
    table(out / "strata.csv", strata)
    with (out / "diagnostics.json").open("x") as f:
        json.dump(diagnostics(records), f, indent=2, allow_nan=False)
    with (out / "verified.json").open("x") as f:
        json.dump(
            dict(
                steps=len(steps),
                training=128 * len(steps),
                evaluation=len(records),
                policies=policies,
                inputs=inputs,
                outputs={
                    str(x.relative_to(out)): sha(x)
                    for x in sorted(out.rglob("*"))
                    if x.is_file() and x.name != "verified.json"
                },
            ),
            f,
            indent=2,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("root", "v2", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    main(**vars(parser.parse_args()))
