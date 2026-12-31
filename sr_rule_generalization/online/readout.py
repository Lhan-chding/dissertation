"""Verify the full online pair against the original DEV and native controls."""

import argparse
import json
import math
from itertools import islice
from pathlib import Path
from statistics import mean

from sr_rule_generalization.diagnosis.half_readout import OLD, outcomes, paired
from sr_rule_generalization.diagnosis.half_readout import ROOT as HISTORY
from sr_rule_generalization.diagnosis.qwen import FROZEN, GEMMA, signal
from sr_rule_generalization.formal.readout import REFERENCE, check_group, check_step
from sr_rule_generalization.formal.schedule import ARMS
from sr_rule_generalization.g4u.readout import endpoint
from sr_rule_generalization.online.views import near
from sr_rule_generalization.v4.paired import keyed, load, need, rows, sha, table

ROOT = Path("artifacts/sr_rule_gemma_online8_20261231")


def canonical(x, base, view):
    # Validate the exact rendered input first. The old reader parses the schema
    # from line -2, so present its canonical line order on a temporary copy.
    r = x["r"]
    i = x["draw"] % 2
    original = base["prompt"]
    prompt = near(original) if i else original
    need(
        view["key"] == x["key"]
        and view["hashes"][0] == base["prompt_tensor_hash"]
        and len(set(view["hashes"])) == 2
        and r["view"] == i
        and r["prompt"] == r["model_input"]["prompt"] == prompt
        and r["prompt_tensor_hash"] == r["input_routing"]["input_tensor_hash"] == view["hashes"][i]
        and r["prompt_token_count"] == base["prompt_token_count"] == len(view["alternate_ids"][0]),
        "unmatched rendered input",
    )
    return dict(x, r=dict(r, prompt=original, model_input=dict(r["model_input"], prompt=original)))


def validate_credit(g, arm):
    keep = int(arm == "M50" or g["side"] == "X")
    p = sum(g["J"]) / 8
    sd = math.sqrt(p * (1 - p))
    raw = [(j - p) / sd if sd else 0.0 for j in g["J"]]
    need(
        g["arm"] == arm
        and g["policy_keep"] == keep
        and g["kl_keep"] == 1
        and g["A_raw"] == raw
        and g["A_used"] == [a * keep for a in raw],
        "credit or mask",
    )


def diagnose(g, items, base, condition):
    schema = json.loads(base["prompt"].splitlines()[-2])
    values = [endpoint(x, schema, g["side"] + g["variant"]) for x in items]
    src = [x["source"] for x in values]
    need(g["J"] == [x["J"] for x in values] and g["c"] == [x["c"] for x in values], "labels")
    sig = signal(
        g["side"], g["variant"], 1, g["J"], g["c"], src, [x["calc"] == "correct" for x in values]
    )
    keep = g["policy_keep"]
    return dict(
        condition=condition,
        arm=g["arm"],
        step=g["step"],
        key=g["input_key"],
        side=g["side"],
        variant=g["variant"],
        keep=keep,
        active=sig["active"],
        both=sig["both_sources"],
        direct=sig["direct_raw"],
        clean=sig["direct_both_calc_correct"],
        kept=keep * sig["direct_raw"],
        invalid=sum(1 - x["valid"] for x in values),
        even_report=src[::2].count("X"),
        odd_report=src[1::2].count("X"),
        even_chart=src[::2].count("C"),
        odd_chart=src[1::2].count("C"),
    )


def train(arm, tasks, match):
    folder = ROOT / arm
    done = load(folder / "done.json")
    identity = done["identity"]
    need(
        done["step"] == identity["train_steps"] == 8
        and identity["eval_steps"] == [4, 8]
        and identity["code"] == sha(ROOT / "CODE.sha256")
        and identity["origin"] == sha(GEMMA / "registration.json")
        and done["sha"] == sha(folder / "train.jsonl")
        and load(folder / "regression.json")["passed"] == 182,
        "registration",
    )
    new = keyed(rows(folder / "train.jsonl"), 1024)
    with (GEMMA / arm / "train.jsonl").open() as f:
        old = keyed([json.loads(s) for s in islice(f, 1024)], 1024)
    log, signals = [], []
    prior, policy = None, REFERENCE
    for n in range(1, 9):
        sub = folder / f"steps/{n:02}"
        proof = check_step(sub, arm, n, prior, policy, identity)
        if n == 5 and arm == "MZERO_C":
            update = load(sub / "UPDATE.json")
            need(
                update["recovery_code"] == sha(ROOT / "RECOVER.sha256")
                and load(sub / "COMMIT.json")["files"]["state.pt"]
                == "9b8e72eeaaaf579141728dcced6b691bf6bb556ea91e0eaec1e9b295622126eb"
                and load(sub / "TIMING.json")["status"] == "UNKNOWN_DISK_QUOTA"
                and proof["seconds"] is None
                and proof["peak_GiB"] is None,
                "recovery provenance",
            )
        log.append(proof)
        traces = rows(sub / "TRACES.jsonl")
        groups = rows(sub / "groups.jsonl")
        control = rows(GEMMA / arm / f"steps/{n:02}/groups.jsonl")
        need(len(traces) == 128 and len(groups) == 16, "coverage")
        for slot, (g, h) in enumerate(zip(groups, control, strict=True)):
            k = g["input_key"]
            need(k == h["input_key"] == f"B.M50.{n:02}.{slot:02}", "key order")
            base = old[k, 0]["r"]
            view = load(folder / "views" / (k + ".json"))
            t = dict(
                tasks[k], prompt=base["prompt"], image_sha256=base["model_input"]["image_sha256"]
            )
            items = [new[k, i] for i in range(8)]
            normalized = [canonical(x, base, view) for x in items]
            validate_credit(g, arm)
            check_group(g, normalized, traces[8 * slot : 8 * slot + 8], t, policy)
            for x in items:
                r = x["r"]
                need(str(r["job_id"]) == ("1834134" if n <= 5 else "1834326"), "sampler restart")
                values = [r["prompt_tensor_hash"], str(r["group_seed"]), str(r["draw_seed"])]
                if n == 1:
                    values.extend([r["tokens"], r["sampler_logprobs"], x["s"]])
                key = (k, x["draw"])
                need(match.setdefault(key, values) == values, "cross-arm stream or START drift")
            signals.extend(
                [
                    diagnose(g, items, base, "online"),
                    diagnose(h, [old[k, i] for i in range(8)], base, "native"),
                ]
            )
        prior, policy = proof["commit"], proof["policy"]
    need(policy == done["policy"], "final adapter")
    return identity, log, signals


def panel(folder, name, arm, n, policy, dev, identity=None):
    done = load(folder / "done.json")
    need(
        done["arm"] == arm
        and done["step"] == n
        and done["policy"] == policy
        and done["sha"] == sha(folder / "eval.jsonl")
        and (identity is None or done["identity"] == identity),
        "DEV receipt",
    )
    return outcomes(rows(folder / "eval.jsonl"), name, n, policy, dev)


def probe(arm, n, policy):
    d = load(ROOT / arm / ("start.json" if not n else f"probe{n}.json"))
    pairs = d["probe"]
    need(
        policy == d["policy"]
        and len(pairs) == 64
        and all(len(p) == 2 and all(map(math.isfinite, p)) for p in pairs),
        "probe",
    )
    for metric, index in (("first", 0), ("digits", 1)):
        c, x = ([p[index] for p in pairs[i::2]] for i in range(2))
        yield dict(
            arm=arm,
            step=n,
            metric=metric,
            C=mean(c),
            X=mean(x),
            bias=(mean(c) + mean(x)) / 2,
            discrimination=mean(c) - mean(x),
            correct_order=sum(a > b for a, b in zip(c, x, strict=True)),
        )


def contrast(a, b):
    result = paired(a, b)

    def strict(data):
        return {i for i in range(0, 64, 2) if data[i]["strict"] and data[i + 1]["strict"]}

    result.update(strict_in=len(strict(a) - strict(b)), strict_out=len(strict(b) - strict(a)))
    for s in "CX":
        pairs = [(u, v) for u, v in zip(a, b, strict=True) if u["side"] == s]
        for name, sign in (("to", 1), ("from", -1)):
            changes = [
                (u, v)
                for u, v in pairs
                if u["c"] - v["c"] == sign and {u["source"], v["source"]} == {"C", "X"}
            ]
            result[name + s] = len(changes)
            result[name + s + "_clean"] = sum(
                u["calc"] == v["calc"] == "correct" for u, v in changes
            )
    return result


def main(out):
    tasks = {t["key"]: t for t in rows(FROZEN)}
    dev = [x for x in rows(OLD / "pilot/records.jsonl") if x["key"].startswith("B.DEV.")]
    start = outcomes(dev, "START", 0, REFERENCE, dev)
    log, signals, probes, match, panels = [], [], [], {}, {}
    results = [contrast(start, start)]
    identity = None
    for arm in ARMS:
        current, steps, groups = train(arm, tasks, match)
        need(identity is None or identity == current, "registration differs")
        identity = current
        log.extend(steps)
        signals.extend(groups)
        probes.extend(probe(arm, 0, REFERENCE))
        for n in (4, 8):
            policy = steps[n - 1]["policy"]
            probes.extend(probe(arm, n, policy))
            old = load(GEMMA / arm / f"steps/{n:02}/UPDATE.json")["policy_sha256"]
            key = f"{arm}_{n}"
            panels[arm, n] = panel(ROOT / key, arm, arm, n, policy, dev, identity)
            panels["old" + arm, n] = panel(HISTORY / key, "old" + arm, arm, n, old, dev)
            results.extend(
                [
                    contrast(panels[arm, n], start),
                    contrast(panels["old" + arm, n], start),
                    contrast(panels[arm, n], panels["old" + arm, n]),
                ]
            )
    need(len(match) == 1024 and len({x["base"] for x in log}) == 1, "paired training")
    for n in (4, 8):
        results.append(contrast(panels["M50", n], panels["MZERO_C", n]))
    summary = []
    for arm in ARMS:
        for cond in ("native", "online"):
            for side in "CX":
                data = [
                    g
                    for g in signals
                    if g["arm"] == arm
                    and g["side"] == side
                    and g["condition"] == cond
                    and g["variant"] == "D"
                ]
                need(len(data) == 48, "conflict count")
                summary.append(
                    dict(
                        arm=arm,
                        condition=cond,
                        side=side,
                        **{
                            k: sum(g[k] for g in data)
                            for k in (
                                "active",
                                "both",
                                "direct",
                                "clean",
                                "kept",
                                "invalid",
                                "even_report",
                                "odd_report",
                                "even_chart",
                                "odd_chart",
                            )
                        },
                    )
                )
    out.mkdir(parents=True, exist_ok=False)
    for name, data in [
        ("steps", log),
        ("signals", signals),
        ("summary", summary),
        ("probes", probes),
        ("dev", start + [x for p in panels.values() for x in p]),
        ("comparison", results),
    ]:
        table(out / (name + ".csv"), data)
    print(
        "Verified",
        len(log),
        "updates,",
        len(match),
        "paired draws. Peak GiB",
        max(x["peak_GiB"] for x in log if x["peak_GiB"] is not None),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
