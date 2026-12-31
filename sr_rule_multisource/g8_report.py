"""Paired root transitions and error audit; no decoding or parameter updates."""

from collections import Counter

from sr_rule_mechanism.runtime.training import load_json, read_rows, require, sha

from . import dev96, g8_evidence, step4
from .scoring import _native
from .step4_g8 import OUT


def transition(left, right, metric):
    require(len(left) == len(right) == 32 and left.keys() == right.keys(), "Unmatched roots")
    return {
        state: [k for k, v in left.items() if (bool(v[metric]), bool(right[k][metric])) == bits]
        for state, bits in (
            ("gain", (False, True)),
            ("loss", (True, False)),
            ("kept", (True, True)),
            ("neither", (False, False)),
        )
    }


def main():
    import g8

    parser, _ = _native(step4.BUNDLE_PATH)
    panel = g8.panel()
    final = (OUT / "scores768.jsonl").exists()
    scores = read_rows(OUT / ("scores768.jsonl" if final else "start256.jsonl"))
    paired = g8.summarize(scores)
    require(
        paired == load_json(OUT / ("paired.json" if final else "verified_start.json")),
        "Changed score table",
    )
    transitions = {}
    metrics = ("hit_group", "F_positive", "C_over_R", "C_over_T", "C_over_either", "complete_group")
    full = {}
    for arm, q in paired["per_input"].items():
        vals = [x for x in scores if x["arm"] == arm]
        details = [g8_evidence.diagnose(panel[s["key"]], s["full_text"], s, parser) for s in vals]
        dev96.stable(OUT / (arm + "_cells.jsonl"), details, True)
        stats = g8_evidence.summarize(details)
        stats.update(
            all_hits=sum(r["target"] == 8 for r in q.values()),
            all_J=sum(r["J_train"] == 8 for r in q.values()),
            histogram={str(k): v for k, v in Counter(r["target"] for r in q.values()).items()},
            S=sum(s["S"] for s in vals),
            A=sum(s["A"] for s in vals),
        )
        require(
            stats["complete_wrong"] == paired["panels"]["all"]["counts"][arm]["complete_wrong"],
            "Cell audit discrepancy",
        )
        full[arm] = stats
    if final:
        roots = paired["per_input"]
        for a, b in (("START", "ONE_4"), ("START", "BI_4"), ("ONE_4", "BI_4")):
            transitions[a + " to " + b] = {f: transition(roots[a], roots[b], f) for f in metrics}
    dev96.stable(
        OUT / ("evidence.json" if final else "baseline_evidence.json"),
        dict(
            by_arm=full,
            transitions=transitions,
            code=sha(__file__),
            audit=sha(g8_evidence.__file__),
        ),
    )
    print(full)


if __name__ == "__main__":
    main()
