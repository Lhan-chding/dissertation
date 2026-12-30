"""Private B3 projections of one unchanged, complete model response."""

from __future__ import annotations

import hashlib
import importlib.util
from functools import lru_cache
from pathlib import Path

from sr_rule_mechanism.runtime import scorer

TASK_B_SHA256 = "01ca5fd45476e8e9724b030a4762722f41db01c20a05a4e34f2eff4f9c4e74dd"
SCORER_SHA256 = "e165c2bd55e606b09a79ab5641e93cb29b3f91ff44c1ca0fb2cfbe1ac35cd4d4"


def _private_module(name, path, expected_sha256):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError(f"Changed native scoring source {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _validation_mode(task):
    """The old generator requires nonconstant, same-sign offsets or a full tie.

    B3 instead samples from the chart grid independently by category. Validate
    the original schema, actual cells and sum direction before any projection
    with a new offset pattern reaches the unchanged B oracle.
    """
    world, query, report = task["world"], task["query"], task["report_beta"]
    names = world["categories"]
    selected = query["selected_categories"]
    if (
        task["schema"] != "srmech2-task-b-v1"
        or task["authority"] not in ("chart", "report")
        or len(names) != 8
        or len(set(names)) != 8
        or not all(type(c) is str for c in names)
        or set(world["series"]) != {"Alpha", "Beta"}
        or world["domain"] != [10, 90]
        or set(report) != set(names)
        or query["family"] != "EXPLICIT_SUBSET_SOURCE"
        or query["aggregate"] not in ("sum", "mean")
        or query["k"] not in (2, 3, 4)
        or len(selected) != query["k"]
        or len(set(selected)) != len(selected)
        or not set(selected) <= set(names)
    ):
        raise ValueError("Invalid B projection schema")
    for cells in (*world["series"].values(), report.values()):
        if len(cells) != 8 or any(type(v) is not int or not 10 <= v <= 90 for v in cells):
            raise ValueError("Invalid B projection cells")
    chart = dict(zip(names, world["series"]["Beta"], strict=True))
    delta = [report[c] - chart[c] for c in selected]
    if task["conflict"] is False and report == chart:
        return "native"
    total = sum(delta)
    if (
        task["conflict"] is not bool(total)
        or any(bool(d) != bool(total) for d in delta)
        or task["delta_sign"] != (1 if total >= 0 else -1)
    ):
        raise ValueError("Inconsistent B projection offsets")
    if all(delta) and (min(delta) > 0 or max(delta) < 0) and len(set(delta)) > 1:
        return "native"
    if any(v not in range(12, 91, 6) for v in (*chart.values(), *report.values())):
        raise ValueError("Off-grid B3 projection")
    if not total:
        return "b3_selected_tie"
    return "b3_constant_offset" if len(set(delta)) == 1 else "b3_mixed_sign"


@lru_cache(maxsize=2)
def _native(bundle):
    """Isolate the generator check from the original scorer and all other jobs."""
    if not __debug__:
        raise RuntimeError("Native validation requires Python assertions")
    b = _private_module("_b3_task_b", Path(bundle) / "tools/task_b/task_b_core.py", TASK_B_SHA256)
    native_validate = b.validate_task

    def validate(task):
        if _validation_mode(task) == "native":
            return native_validate(task)
        return True

    b.validate_task = validate
    runtime = _private_module(
        scorer.__package__ + "._b3_scorer", Path(scorer.__file__), SCORER_SHA256
    )
    # The B_VALUES branch does not use the A_TIES measurement module.
    runtime._scoring_modules = lambda bundle: (None, b)
    return b, runtime.score_response


def _parse(b, text, finish, answer):
    try:
        obj = b.parse_object(text)
    except (ValueError, TypeError, ArithmeticError, RecursionError):
        return None, 0
    try:
        hit = int(b.exact(obj["answer"]) == b.exact(answer))
    except (KeyError, ValueError, TypeError, ArithmeticError):
        hit = 0
    # Native c_strict is zero on incomplete generations even for parseable JSON.
    if finish not in ("balanced", "eos"):
        return None, hit
    try:
        entries = b._bindings(obj["bindings"])
        values = {entry["category"]: b.exact(entry["operand"]) for entry in entries}
    except (KeyError, ValueError, TypeError, ArithmeticError):
        return None, hit
    # Repeated categories are classified as OTHER by the native B task.
    return (values if len(values) == len(entries) else {}), hit


def score(row, text, finish, bundle, *, d3=None):
    """Score the same full text in every projection. Never cache H replay."""
    import bridge

    if not isinstance(text, str) or not isinstance(finish, str) or not finish:
        raise ValueError("Missing generation or finish reason")
    b, native_score = _native(Path(bundle).resolve(strict=True))

    def project(case, raw):
        if case["task_name"] != "B_VALUES" or b.oracle(case["task"]) != case["gold"]:
            raise ValueError("Projection and native oracle disagree")
        return native_score(raw["full_text"], case, raw["finish_reason"])

    raw = {"full_text": text, "finish_reason": finish}
    cases = dict(bridge.native_cases(row))
    projections = {name: project(case, raw) for name, case in cases.items()}
    fields = ("S", "B", "A", "json_valid", "J_train", "J_eval", "c_strict")
    bits = {
        name: {field: int(0 if p[field] is None else p[field]) for field in fields}
        for name, p in projections.items()
    }
    bindings, exact_final = _parse(b, text, finish, row["private"]["answers"][row["authority"]])
    merged = bridge.merge_native(row, bits, bindings)
    if exact_final != merged["A"]:
        raise ValueError("Exact answer parser disagrees with native score")
    merged.update(
        exact_final=exact_final,
        c_strict=merged["target"],
        projections=projections,
        validation={name: _validation_mode(case["task"]) for name, case in cases.items()},
    )
    if row["variant"] == "H" and row["authority"] in ("R", "T"):
        if d3 is None:
            raise ValueError("H report requires a matched D3 for replay")
        replay = bridge.check_h_replay(row, d3, raw, project)
        if replay[0] != projections[row["authority"]]:
            raise ValueError("H replay changed native score")
        merged["h_replay"] = dict(zip(("original", "swapped", "d3"), replay, strict=True))
    return merged
