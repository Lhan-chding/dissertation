"""Read-only C-authority diagnostics for the frozen D3 G8 panel.

All matches are numeric coincidences within the requested category. An Alpha
value may also equal a report value. Flags overlap and never alter native scores.
"""

from collections import Counter


def _evidence_cells(text, parser):
    try:
        obj = parser.parse_object(text)
    except (ArithmeticError, TypeError, ValueError, RecursionError):
        return []
    cells = obj.get("evidence") if isinstance(obj, dict) else None
    return [x for x in cells if isinstance(x, dict)] if isinstance(cells, list) else []


def _cell(category, gold, series, beta, bindings):
    """Keep strict singleton correctness apart from ever seeing the right value."""
    operands = [v for c, v in bindings or () if c == category]
    if bindings is None:
        destination = "INVALID"
    elif not operands:
        destination = "MISSING"
    elif len(operands) > 1:
        destination = "DUPLICATE"
    else:
        destination = next((s for s in "CRT" if gold[s] == operands[0]), "OTHER")
    flags = set()
    if not beta:
        flags.add("missing_beta")
        flags.add("wrong_series" if series else "missing_category")
    if len(beta) > 1 or None in beta:
        flags.add("protocol")
    for value in beta:
        if value is None or value == gold["C"]:
            continue
        matched = {s for s in ("Alpha", "R", "T") if gold[s] == value}
        if "Alpha" in matched:
            flags.update(("wrong_series", "alpha_as_beta"))
        for source in matched.intersection("RT"):
            flags.update(("report_as_beta", source + "_as_beta"))
        if not matched:
            flags.add("other_misread")
    return dict(
        category=category,
        gold=gold,
        series=series,
        beta=beta,
        operands=operands,
        destination=destination,
        ever_correct=gold["C"] in beta,
        strict_correct=beta == [gold["C"]],
        flags=sorted(flags),
    )


def diagnose(row, text, assessed, parser):
    """Use dev96.assess fields and the same native parser. Do not repair any cells."""
    p = row["private"]
    if row["authority"] != "C" or row["variant"] != "D3" or row["key"] != assessed["key"]:
        raise ValueError("Expected the matching D3 chart row")
    alpha = dict(zip(p["world"]["categories"], p["world"]["series"]["Alpha"], strict=True))
    raw_cells = _evidence_cells(text, parser)
    cells = []
    for c in p["query"]["selected_categories"]:
        gold = {s: str(p["values"][s][c]) for s in "CRT"}
        if len(set(gold.values())) != 3:
            raise ValueError("Ambiguous chart/report values in D3")
        gold["Alpha"] = str(alpha[c])
        series = [
            x.get("series") if isinstance(x.get("series"), str) else None
            for x in raw_cells
            if x.get("category") == c
        ]
        beta = assessed["explicit_beta"][c]
        if series.count("Beta") != len(beta):
            raise ValueError("Mismatch with native evidence extraction")
        cells.append(_cell(c, gold, series, beta, assessed["bindings"]))
    present = any(x["beta"] for x in cells)
    complete = all(x["strict_correct"] for x in cells)
    if (present, complete) != (assessed["evidence_C_present"], assessed["evidence_C_complete"]):
        raise ValueError("Changed definition of chart evidence")
    if not assessed["json_valid"] and present:
        raise ValueError("Chart evidence on invalid JSON")
    flags = {flag for x in cells for flag in x["flags"]}
    if not any(v["V"] and v["certificate_grammar"] for v in assessed["projections"].values()):
        flags.add("protocol")
    return dict(
        root_id=row["root_id"],
        key=row["key"],
        draw=assessed["draw"],
        source=assessed["source"],
        present=present,
        complete=complete,
        target=assessed["target"],
        flags=sorted(flags) if present and not complete else [],
        cells=cells,
    )


def _usage(details):
    """Count one requested category per draw even if a Beta cell is repeated."""
    seen = [(d["root_id"], c) for d in details for c in d["cells"] if c["ever_correct"]]
    unresolved = {"INVALID", "DUPLICATE"}
    missed = [(r, c) for r, c in seen if c["destination"] not in unresolved | {"C"}]
    return dict(
        correct_ever=len(seen),
        correct_once=sum(c["strict_correct"] for _, c in seen),
        destination=Counter(c["destination"] for _, c in seen),
        unresolved=sum(c["destination"] in unresolved for _, c in seen),
        not_bound=len(missed),
        not_bound_distinct_root_category=len({(r, c["category"]) for r, c in missed}),
        not_bound_by_category=Counter(c["category"] for _, c in missed),
    )


def summarize(details):
    """Aggregate one arm, with separate denominators for answers and cells."""
    incomplete = [d for d in details if d["present"] and not d["complete"]]
    wrong = [d for d in details if d["complete"] and not d["target"]]
    return dict(
        n=len(details),
        present=sum(d["present"] for d in details),
        complete=sum(d["complete"] for d in details),
        incomplete=len(incomplete),
        reasons=Counter(f for d in incomplete for f in d["flags"]),
        combinations=Counter("+".join(d["flags"]) for d in incomplete),
        complete_wrong=len(wrong),
        complete_wrong_sources=Counter(d["source"] for d in wrong),
        complete_wrong_cells=_usage(wrong),
        all_cells=_usage(details),
    )
