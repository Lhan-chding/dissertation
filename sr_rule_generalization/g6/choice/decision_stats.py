"""Only actual terminal rewards can contribute to policy advantages."""


def gate(data):
    if len(data) != 80 or len({d["key"] for d in data}) != 80:
        raise ValueError("incomplete decision panel")
    stats = {}
    for block in ("DEV", "TRAIN"):
        selected = [r for d in data if d["block"] == block for r in d["chosen"]]
        if len(selected) != {"DEV": 64, "TRAIN": 128}[block]:
            raise ValueError("incomplete block")
        stats[block] = dict(
            n=len(selected),
            valid=sum(r["valid"] for r in selected),
            truncated=sum(r["truncated"] for r in selected),
        )
    groups = []
    for row in data:
        if row["block"] != "TRAIN":
            continue
        items = row["chosen"]
        if len(items) != 8:
            raise ValueError("wrong group size")
        j = [r["J"] for r in items]
        c = [r["c"] for r in items]
        sources = [r["source"] for r in items]
        num = 8 * sum(a * b for a, b in zip(j, c, strict=True)) - sum(j) * sum(c)
        side = row["cell"][0]
        both = {"C", "X"} <= set(sources)
        direct = (
            row["cell"].endswith("D")
            and both
            and num > 0
            and any(r["source"] == side and r["J"] == 1 and r["c"] == 1 for r in items)
            and any(
                r["source"] in {"C", "X"} and r["source"] != side and r["J"] == 0 for r in items
            )
        )
        groups.append(
            dict(
                key=row["key"],
                cell=row["cell"],
                J=j,
                c=c,
                sources=sources,
                both=both,
                mixed=0 < sum(j) < 8,
                num=num,
                direct=direct,
            )
        )
    checks = {
        b: s["valid"] >= 0.9 * s["n"] and s["truncated"] <= 0.05 * s["n"] for b, s in stats.items()
    }
    checks["mixed"] = sum(g["mixed"] for g in groups) >= 4
    for k in ("CD", "XD"):
        side = [g for g in groups if g["cell"] == k]
        if len(side) != 6:
            raise ValueError("conflict count")
        checks[k] = any(g["direct"] for g in side)
    return dict(format=stats, groups=groups, checks=checks, passed=all(checks.values()))


def summarize(rows):
    dev = [r for r in rows if r["block"] == "DEV"]
    if len(dev) != 64:
        raise ValueError("dev coverage")
    pairs = list(zip(dev[::2], dev[1::2], strict=True))
    if any(a["root"] != b["root"] or a["cell"] != "CD" or b["cell"] != "XD" for a, b in pairs):
        raise ValueError("pair order")
    result = {}
    for metric in ("c", "J", "route_correct"):
        for view in ("observed", "expected", "raw_expected"):

            def value(r, metric=metric, view=view):
                if view == "observed":
                    return r["chosen"][0][metric]
                p = r["p"] if view == "expected" else r["raw_p"]
                return p * r["options"]["C"][0][metric] + (1 - p) * r["options"]["X"][0][metric]

            result[metric + "_" + view] = dict(
                C=sum(value(a) for a, _ in pairs) / 32,
                X=sum(value(b) for _, b in pairs) / 32,
                both=sum(value(a) * value(b) for a, b in pairs) / 32,
            )
    for key in ("p", "raw_p", "logit"):
        result[key] = dict(
            bias=sum(a[key] + b[key] for a, b in pairs) / 64,
            gap=sum(a[key] - b[key] for a, b in pairs) / 32,
        )
    return result
