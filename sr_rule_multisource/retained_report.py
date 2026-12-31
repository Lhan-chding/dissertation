"""Summarize matched source switching. The unit is one world, never a draw."""

from collections import Counter

from sr_rule_mechanism.runtime.training import require


def diff(pairs):
    cells = Counter((a, b) for a, b in pairs)
    require(
        len(pairs) == 32 and all(a in (0, 1) and b in (0, 1) for a, b in pairs), "Need all roots"
    )
    return dict(
        gain=cells[0, 1],
        loss=cells[1, 0],
        kept=cells[1, 1],
        neither=cells[0, 0],
        delta_pp=100 * (cells[0, 1] - cells[1, 0]) / 32,
    )


def summarize(scores):
    rows = {(s["arm"], s["root_id"], s["condition"], s["authority"]): s for s in scores}
    roots = sorted({s["root_id"] for s in scores})
    require(len(rows) == len(scores) == 512 and len(roots) == 32, "Missing or duplicated row")
    counts = {}
    table = {}
    for arm in ("START", "M50"):
        by_root = {r: {} for r in roots}
        counts[arm] = {}
        for cond in ("D2", "RT", "TR"):
            roles = "CR" if cond == "D2" else "CRT"
            block = {}
            for role in roles:
                group = [rows[arm, r, cond, role] for r in roots]
                require(
                    all(s["target"] == int(s["source"] == role) for s in group), "Ambiguous target"
                )
                block[role] = {
                    f: sum(s[f] for s in group)
                    for f in (
                        "target",
                        "J_train",
                        "J_eval",
                        "S",
                        "A",
                        "json_valid",
                        "truncated",
                        "evidence_C_present",
                        "evidence_C_complete",
                    )
                }
                block[role]["sources"] = Counter(s["source"] for s in group)
            for r, results in by_root.items():
                g = {a: rows[arm, r, cond, a] for a in roles}
                values = {a: s["target"] for a, s in g.items()}
                results[cond] = dict(
                    **values,
                    Q=int(all(values.values())),
                    J=int(all(s["J_eval"] for s in g.values())),
                    CR=values["C"] * values["R"],
                )
                if cond != "D2":
                    results[cond].update(RT=values["R"] * values["T"], CT=values["C"] * values["T"])
            block["joint"] = {
                k: sum(x[cond][k] for x in by_root.values()) for k in by_root[roots[0]][cond]
            }
            counts[arm][cond] = block
        for x in by_root.values():
            x["both"] = {k: v * x["TR"][k] for k, v in x["RT"].items()}
        counts[arm]["both"] = {
            k: sum(x["both"][k] for x in by_root.values()) for k in by_root[roots[0]]["both"]
        }
        counts[arm]["D2_to_both"] = {
            k: diff([(x["D2"][k], x["both"][k]) for x in by_root.values()])
            for k in ("C", "R", "CR")
        }
        counts[arm]["RT_to_TR"] = {
            k: diff([(x["RT"][k], x["TR"][k]) for x in by_root.values()])
            for k in by_root[roots[0]]["both"]
        }
        table[arm] = by_root
    paired = {
        c: {
            k: diff([(table["START"][r][c][k], table["M50"][r][c][k]) for r in roots])
            for k in table["START"][roots[0]][c]
        }
        for c in ("D2", "RT", "TR", "both")
    }
    return dict(counts=counts, paired=paired, roots=table)
