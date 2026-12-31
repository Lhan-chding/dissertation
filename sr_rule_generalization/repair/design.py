"""Public proposal prompts, frozen grouping and two-gradient projection."""

import json
import math


def need(ok, message):
    if not ok:
        raise ValueError(message)


def proposal(prompt, side):
    lines = prompt.splitlines()
    need(
        len(lines) == 7
        and lines[0].startswith("REPORT BETA: ")
        and lines[-1]
        in ("Active source for every field: CHART", "Active source for every field: REPORT"),
        "G4F prompt",
    )
    report, query, _, instructions, output, schema, _ = lines
    obj = json.loads(schema)
    need(
        len(obj["evidence"]) in (2, 3)
        and {x["series"] for x in obj["evidence"]} in ({"Beta"}, {"ReportBeta"}),
        "template",
    )
    action = {
        "C": "Read each requested value from the number printed above the "
        "orange Beta bar in the image. Ignore the report completely.",
        "X": "Ignore the image completely. For each requested category, find the "
        "object with that category in REPORT BETA and copy its value exactly.",
    }[side]
    fixed = "Copy the series labels in the JSON template literally. They only specify formatting."
    return "\n".join([query, instructions, output, schema, fixed, action, report, action])


def layout(mixed):
    return [[("CX"[j ^ (i % 2 if mixed else 0)], i) for i in range(8)] for j in range(2)]


def direct(side, variant, records):
    need(side in "CX" and variant in ("D", "E") and len(records) == 8, "group")
    j = [r["J_train"] for r in records]
    c = [r["c_strict"] for r in records]
    need(set(j + c) <= {0, 1}, "native scores")
    cov = 8 * sum(x * y for x, y in zip(j, c, strict=True)) - sum(j) * sum(c)
    return bool(
        variant == "D"
        and cov > 0
        and any(r["source"] == side and r["J_train"] == r["c_strict"] == 1 for r in records)
        and any(
            r["source"] in ("C", "X") and r["source"] != side and not r["J_train"] for r in records
        )
    )


def correction(cos, u, v):
    """Return additive coefficients on unit gradients. u,v are signed moves on those axes."""
    need(all(math.isfinite(x) for x in (cos, u, v)) and abs(cos) <= 1 + 1e-9, "projection inputs")
    rho = max(-1.0, min(1.0, cos))
    if max(u, v) <= 0:
        return 0.0, 0.0
    if u > 0 and v <= rho * u:
        return -u, 0.0
    if v > 0 and u <= rho * v:
        return 0.0, -v
    need(abs(rho) < 1, "inconsistent collinear gradients")
    return (rho * v - u) / (1 - rho * rho), (rho * u - v) / (1 - rho * rho)
