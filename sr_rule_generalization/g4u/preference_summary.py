"""Describe pairwise changes, conditioning on the same pre-arithmetic template."""

import json
import math
import statistics
import sys
from pathlib import Path


def describe(a, b):
    differences = [y - x for x, y in zip(a, b, strict=True)]
    return dict(
        n=len(a),
        pre=statistics.mean(a),
        post=statistics.mean(b),
        mean_change=statistics.mean(differences),
        median_change=statistics.median(differences),
        increases=sum(d > 0 for d in differences),
        decreases=sum(d < 0 for d in differences),
        positive_pre=sum(x > 0 for x in a),
        positive_post=sum(x > 0 for x in b),
        crossed_up=sum(x <= 0 < y for x, y in zip(a, b, strict=True)),
        crossed_down=sum(x > 0 >= y for x, y in zip(a, b, strict=True)),
    )


def summarize(receipt):
    rows = receipt["rows"]
    if (
        len(rows) != 64
        or receipt["updates"] != 0
        or receipt["draws"] != 0
        or receipt["post"] != receipt["parent"]["policy"]
        or receipt["post"] == receipt["pre"]
    ):
        raise ValueError("scope or endpoint")
    for i, r in enumerate(rows):
        if (
            r["key"] != f"B.DEV.{i:04}"
            or r["side"] != "CX"[i % 2]
            or r["operation"] != rows[i ^ 1]["operation"]
        ):
            raise ValueError("pairing")
        for end in ("pre", "post"):
            v = r[end]
            if not all(
                math.isfinite(v[name]) for name in ("digits", "first", "sequence")
            ) or not math.isclose(v["digits"], sum(v["chart"]) - sum(v["report"]), abs_tol=1e-7):
                raise ValueError("digit score")
    result = {}
    for op in ("all", "sum", "mean"):
        sample = [x for x in rows if op == "all" or x["operation"] == op]
        for field in ("digits", "first", "sequence"):

            def contrasts(phase, sample=sample, field=field):
                values = [x[phase][field] for x in sample]
                c, x = values[::2], values[1::2]
                return dict(
                    chart_request=c,
                    report_request=x,
                    instruction_gap=[a - b for a, b in zip(c, x, strict=True)],
                    chart_bias=[(a + b) / 2 for a, b in zip(c, x, strict=True)],
                )

            pre, post = contrasts("pre"), contrasts("post")
            result[op + "_" + field] = {k: describe(pre[k], post[k]) for k in pre}
    return result


if __name__ == "__main__":
    print(
        json.dumps(summarize(json.loads(Path(sys.argv[1]).read_text())), indent=2, allow_nan=False)
    )
