"""Matched DEV-64 behavior and frozen paired evidence diagnostic."""

import json
from pathlib import Path

from sr_rule_generalization.g4u import readout as r
from sr_rule_generalization.g4u.preference_summary import summarize


def compare(earlier, later, dest, label):
    out = [r.contrast(a, b, {}) for a, b in zip(earlier, later, strict=True)]
    pairs = r.dev_pairs(out)
    result = dict(all=r.summary(out))
    for cell in ("CD", "XD"):
        result[cell] = r.summary([x for x in out if x["cell"] == cell])
    for op in ("sum", "mean"):
        result[op] = r.summary([x for x in out if x["operation"] == op])
    for k in ("both_c", "both_J", "both_known"):
        result[k] = dict(
            pre=sum(x["pre_" + k] for x in pairs),
            post=sum(x["post_" + k] for x in pairs),
            gain=sum(x["pre_" + k] < x["post_" + k] for x in pairs),
            loss=sum(x["pre_" + k] > x["post_" + k] for x in pairs),
        )
    for side in ("pre", "post"):
        result[side + "_pairs"] = {
            key: sum(x[side + "_sources"] == key for x in pairs)
            for key in sorted({x[side + "_sources"] for x in pairs})
        }
    r.table(dest / f"{label}.csv", out)
    r.table(dest / f"{label}_pairs.csv", pairs)
    return result


def main(parent, control, out):
    pr = parent / "received"
    receipt = r.load(control / "done.json")
    original = r.load(pr / "done.json")
    pref = parent / "preference/result.json"
    need = r.need
    need(
        receipt["arm"] == "MZERO_L"
        and receipt["answers"] == 64
        and receipt["updates"] == 1
        and receipt["automatic_formal"] is False
        and receipt["policy"] != original["policy"]
        and receipt["parent"] == original["parent"] == r.BASE
        and r.sha(control / "preference.json") == receipt["preferences"]
        and r.sha(pref) == "472e2c3966d1c9187eb0b5a8f7aa2527a1b82c99032b59499b67b368f14570f1",
        "identity",
    )
    need(r.sha(control / "pilot/U_B/COMMIT.json") == receipt["commit"], "commit")
    for name, h in r.load(control / "pilot/U_B/COMMIT.json")["files"].items():
        if name != "state.pt":
            need(r.sha(control / "pilot/U_B" / name) == h, name)
    old = r.rows(pr / "pilot/U_B/TRACES.jsonl")
    new = r.rows(control / "pilot/U_B/TRACES.jsonl")
    need(len(old) == len(new) == 128, "batch")
    for a, b in zip(old, new, strict=True):
        need(
            all(
                a[k] == b[k]
                for k in [
                    "slot",
                    "row_id",
                    "draw",
                    "tokens",
                    "sampler_logprobs",
                    "train_logprobs",
                    "reference_logprobs",
                    "masks",
                    "kl",
                ]
            ),
            "different update inputs",
        )
        need(
            a["native"] == a["masks"]["M50"]["native"]
            and b["native"] == b["masks"]["MZERO_L"]["native"],
            "wrong policy term",
        )
    arms = {}
    for label, folder, digest in [
        ("g0", pr / "pilot", r.BASE),
        ("M50", pr / "post", original["records"]),
        ("MZERO_L", control / "post", receipt["records"]),
    ]:
        path = folder / "records.jsonl"
        need(r.sha(path) == digest, "ledger")
        panel = r.rows(path)[:64]
        need(
            len(panel) == 64
            and all(x["key"] == f"B.DEV.{i:04}" and x["draw"] == 0 for i, x in enumerate(panel)),
            "DEV",
        )
        arms[label] = panel
    out.mkdir(exist_ok=False)
    results = {}
    for arm in ("M50", "MZERO_L"):
        results[arm] = compare(arms["g0"], arms[arm], out, arm)
    direct = []
    for m, z in zip(arms["M50"], arms["MZERO_L"], strict=True):
        direct.append(
            dict(
                key=m["key"],
                source_M50=m["s"]["source"],
                source_MZERO=z["s"]["source"],
                c_M50=m["s"]["c_strict"],
                c_MZERO=z["s"]["c_strict"],
                J_M50=m["s"]["J_eval"],
                J_MZERO=z["s"]["J_eval"],
                same_text=int(m["r"]["full_text"] == z["r"]["full_text"]),
            )
        )
    r.table(out / "direct.csv", direct)
    results["direct"] = dict(
        same_source=sum(a["source_M50"] == a["source_MZERO"] for a in direct),
        same_text=sum(a["same_text"] for a in direct),
    )
    p = r.load(pref)
    q = r.load(control / "preference.json")
    need(q["policy"] == receipt["policy"] and p["post"] == original["policy"], "probe weights")
    results["gpu_query"] = {
        "M50": p["gpu"],
        "MZERO_L": r.load(control / "pilot/protocol.json")["gpu"],
    }
    results["probe_M50"] = summarize(p)
    for x, y in zip(p["rows"], q["rows"], strict=True):
        need(x["key"] == y["key"] and x["side"] == y["side"], "probe key")
        x["post"] = y["score"]
    p.update(parent=receipt, post=receipt["policy"])
    results["probe_MZERO_L"] = summarize(p)
    (out / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(results["direct"], results["gpu_query"])
    for arm in ("M50", "MZERO_L"):
        s = results[arm]
        print(arm, s["both_c"], s["both_J"], s["post_pairs"])
        for key in ["CD", "XD", "all", "sum", "mean"]:
            print(
                key,
                {
                    k: s[key][k]
                    for k in [
                        "pre_c",
                        "post_c",
                        "pre_J",
                        "post_J",
                        "switch",
                        "same_operands_calc_gain",
                        "same_operands_calc_loss",
                    ]
                },
            )
        print(arm, results["probe_" + arm]["all_digits"])


if __name__ == "__main__":
    d = Path("artifacts/sr_rule_gemma_native_control_20261230")
    main(Path("artifacts/sr_rule_gemma_step_20261230"), d / "received", d / "paired")
