"""Offline cross-check of route draws, raw answers, feedback and paired changes."""

import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

from sr_rule_generalization.g4u.readout import BASE, endpoint
from sr_rule_generalization.g6.choice.decision_stats import gate, summarize
from sr_rule_generalization.g6.choice.prompts import execute
from sr_rule_generalization.v4.paired import keyed, load, need, rows, sha

ARMS = ("M50", "MZERO_L")
G5 = "5a9040650a38263128a9c0e7645d88793658118f20ba7afb5bef8d8496d5538f"


def digest(x):
    return hashlib.sha256(
        json.dumps(x, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def ledgers(root, old, report):
    result = {}
    for side, folder, pin in (("C", old, BASE), ("X", report, G5)):
        for which, path, sig, n in (
            ("same", folder, pin, 200),
            ("opposite", root / side, load(root / side / "done.json")["records"], 96),
        ):
            ledger = path / "pilot/records.jsonl"
            need(sha(ledger) == sig, "ledger changed")
            result[side, which] = keyed(rows(ledger), n)
    return result


def check_bank(base, bank, adapter):
    stats = {}
    seen = Counter()
    for row in base:
        side = row["cell"][0]
        key = row["key"]
        for i in range(1 if row["block"] == "DEV" else 8):
            original = bank["C", "same"][key, i]["r"]
            prompt = original["prompt"]
            schema = json.loads(prompt.splitlines()[-2])
            need(
                prompt.endswith({"C": "CHART", "X": "REPORT"}[side])
                and row["operation"] == schema["aggregate"],
                "request",
            )
            for action in "CX":
                which = "same" if side == action else "opposite"
                seen[action, which] += 1
                item = bank[action, which][key, i]
                r, s = item["r"], item["s"]
                f = row["options"][action][i]
                need(f["raw_sha"] == digest(item) and f["job"] == r["job_id"], "raw pin")
                need(
                    r["prompt"] == execute(prompt, action) == r["model_input"]["prompt"]
                    and r["model_input"]["image_sha256"] == original["model_input"]["image_sha256"]
                    and r["policy_sha256"] == r["reference_sha256"] == adapter
                    and all(
                        r[k] == original[k]
                        for k in (
                            "group_seed",
                            "draw_seed",
                            "group_row_index",
                            "sampling_parameters",
                            "model_snapshot",
                            "seed",
                        )
                    ),
                    "pair",
                )
                ep = endpoint(item, schema, row["cell"])
                need(
                    f["route"] == action
                    and f["route_correct"] == int(side == action)
                    and all(
                        ep[k] == f[k] for k in ("valid", "truncated", "J", "J_eval", "source", "c")
                    ),
                    "score",
                )
                block = row["block"] + "_" + row["cell"] + "_" + which
                stats.setdefault(block, Counter()).update(
                    dict(
                        n=1,
                        c=f["c"],
                        J=f["J"],
                        J_eval=f["J_eval"],
                        arithmetic_correct=int(ep["calc"] == "correct"),
                        bound_arithmetic_wrong=int(f["c"] and ep["calc"] == "wrong"),
                        certificate=int(s["certificate_sufficient"] or 0),
                        source_matches_action=int(f["source"] == action),
                    )
                )
    need(len(seen) == 4 and set(seen.values()) == {96}, "coverage")
    return stats


def check_panel(base, panel, uniforms):
    for a, b in zip(base, panel, strict=True):
        need(
            all(a[k] == b[k] for k in ("root", "key", "block", "cell", "operation", "options")),
            "panel drift",
        )
        p = b["p"]
        z = b["logit"]
        need(
            abs(p - (0.25 + 0.5 / (1 + math.exp(-z / 4)))) < 1e-6
            and abs(b["raw_p"] - 1 / (1 + math.exp(-z))) < 1e-6,
            "policy",
        )
        u = uniforms[b["key"]]
        n = 1 if b["block"] == "DEV" else 8
        need(sorted(math.floor(x * n) for x in u) == list(range(n)), "strata")
        actions = ["C" if x < p else "X" for x in u]
        need(
            actions == b["actions"]
            and b["chosen"] == [b["options"][s][i] for i, s in enumerate(actions)],
            "selection",
        )


def check_update(path, arm, identity, base, masks, letters):
    receipt = load(path / "COMMIT.json")
    need(
        receipt["identity"] == identity
        and receipt["arm"] == arm
        and receipt["reference"] == identity["policy"] != receipt["policy"]
        and receipt["reload"]
        and receipt["state"] == load(path / "save.json")["state"]
        and receipt["optimizer_calls"] == receipt["scheduler_calls"] == 1
        and receipt["panel"] == sha(path / "panel.json"),
        "commit",
    )
    traces = load(path / "traces.json")
    need(len(traces) == 128 and load(path / "numerics.json")["kl_token_max"] == 0, "traces")
    for slot, row in enumerate(r for r in base if r["block"] == "TRAIN"):
        m = masks[arm, slot]
        keep = int(arm == "M50" or row["cell"][0] == "C")
        j = [x["J"] for x in row["chosen"]]
        need(
            m["key"] == row["key"]
            and m["J_train"] == j
            and m["policy_keep"] == keep
            and m["kl_keep"] == 1
            and m["denominator"] == 128,
            "mask",
        )
        sd = math.sqrt(mean(j) * (1 - mean(j)))
        for i, action in enumerate(row["actions"]):
            t = traces[8 * slot + i]
            idx = "CX".index(action)
            advantage = (j[i] - mean(j)) / sd if sd else 0
            need(
                t["row_id"] == row["key"] + "." + str(i)
                and t["action"] == action
                and t["tokens"] == [letters[idx]]
                and t["reference_logprobs"]
                == t["train_logprobs"]
                == t["sampler_logprobs"]
                == [row["logprobs"][idx]]
                and t["advantage"] == m["A_used"][i]
                and abs(t["advantage"] - keep * advantage) < 1e-10,
                "gradient inputs",
            )
    return receipt["policy"]


def sensitivity(left, right):
    """Exploratory only. Separate a global chart shift from the same-image cue effect."""

    def dev(panel):
        return [row for row in panel if row["block"] == "DEV"]

    a, b = dev(left), dev(right)
    need(
        len(a) == len(b) == 64 and all(x["key"] == y["key"] for x, y in zip(a, b, strict=True)),
        "alignment",
    )

    def gaps(rows):
        result = []
        for c, x in zip(rows[::2], rows[1::2], strict=True):
            need(c["root"] == x["root"] and (c["cell"], x["cell"]) == ("CD", "XD"), "cue pair")
            result.append(c["p"] - x["p"])
        return result

    after, before = gaps(a), gaps(b)
    changes = [x - y for x, y in zip(after, before, strict=True)]
    return dict(
        delta_gap_pp=100 * mean(changes),
        gap_increased=sum(v > 0 for v in changes),
        gap_decreased=sum(v < 0 for v in changes),
        correctly_ordered_before=sum(v > 0 for v in before),
        correctly_ordered_after=sum(v > 0 for v in after),
        chart_argmax_after=sum(row["raw_p"] > 0.5 for row in a),
        report_argmax_after=sum(row["raw_p"] < 0.5 for row in a),
    )


def paired(left, right):
    def value(row):
        p = row["p"]
        return p * row["options"]["C"][0]["c"] + (1 - p) * row["options"]["X"][0]["c"]

    out = {"exploratory": sensitivity(left, right)}
    for op in ("all", "sum", "mean"):

        def pairs(data, op=op):
            dev = [r for r in data if r["block"] == "DEV" and (op == "all" or r["operation"] == op)]
            return {
                a["root"]: value(a) * value(b)
                for a, b in zip(dev[::2], dev[1::2], strict=True)
                if a["root"] == b["root"]
            }

        a, b = pairs(left), pairs(right)
        need(
            a.keys() == b.keys()
            and len(a)
            == sum(x["block"] == "DEV" and (op == "all" or x["operation"] == op) for x in left) / 2,
            "root coverage",
        )
        delta = [a[k] - b[k] for k in a]
        out[op] = dict(
            n=len(delta),
            positive=sum(x > 0 for x in delta),
            negative=sum(x < 0 for x in delta),
            delta_pp=100 * mean(delta),
        )
    out["dev_changes"] = {
        k: sum(
            a["chosen"][0][k] != b["chosen"][0][k]
            for a, b in zip(left, right, strict=True)
            if a["block"] == "DEV"
        )
        for k in ("route", "source", "c", "J")
    }
    return out


def main(root, old, report):
    path = root / "selector"
    done = load(path / "done.json")
    identity = done["identity"]
    base = load(path / "base.json")
    definition = load(path / "decision.json")
    audit = gate(base)
    need(
        audit == load(path / "gate.json")
        and audit["passed"] == done["gate"]
        and done["updates"] == 2 * done["gate"]
        and not done["formal"],
        "gate",
    )
    need(
        identity["code"] == sha(root / "UPDATE.sha256")
        and identity["base"] == sha(path / "base.json")
        and identity["decision"] == sha(path / "decision.json"),
        "identity",
    )
    result = dict(
        bank=check_bank(base, ledgers(root, old, report), identity["policy"]),
        gate=audit["checks"],
        signals={},
    )
    for cell in ("CD", "XD", "CE", "XE"):
        groups = [g for g in audit["groups"] if g["cell"] == cell]
        result["signals"][cell] = dict(
            groups=len(groups),
            reward=sum(sum(g["J"]) for g in groups),
            **{name: sum(g[name] for g in groups) for name in ("mixed", "both", "direct")},
        )
    check_panel(base, base, definition["uniforms"])
    result["g0"] = summarize(base)
    need(result["g0"] == load(path / "base_summary.json"), "g0 summary")
    if done["gate"]:
        masks = {(m["arm"], m["slot"]): m for m in rows(path / "masks/MASKS.jsonl")}
        need(
            len(masks) == 48
            and load(path / "masks/MASK_TEST.json")["max_abs_error"] == {"A_raw": 0, "A_used": 0},
            "mask verification",
        )
        panels = {}
        policies = set()
        for arm in ARMS:
            policies.add(
                check_update(path / arm, arm, identity, base, masks, definition["letters"])
            )
            panel = panels[arm] = load(path / arm / "panel.json")
            check_panel(base, panel, definition["uniforms"])
            result[arm] = summarize(panel)
            need(result[arm] == load(path / arm / "summary.json"), "arm summary")
            result[arm + "_minus_g0"] = paired(panel, base)
        need(len(policies) == 2, "identical policies")
        result["M50_minus_MZERO_L"] = paired(panels["M50"], panels["MZERO_L"])
    return result


if __name__ == "__main__":
    print(json.dumps(main(*map(Path, sys.argv[1:])), indent=2, allow_nan=False))
