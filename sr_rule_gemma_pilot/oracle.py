"""Native SR-RULE scoring and separate diagnostic counts. No sampling or updates."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

from sr_rule_feedback import evaluate
from sr_rule_feedback.common import BUNDLE, require
from sr_rule_mechanism.runtime import data, scorer


def source_hashes():
    """Bind the scoring bridge, source classifier and the loaded native scoring chain."""
    data.modules(BUNDLE)
    modules = [evaluate, scorer, data]
    legacy = BUNDLE / "reference/cluster_sources/locked_dependencies/legacy_files"
    native = legacy / "vendor/native_src"
    for name in (
        "task_b_core",
        "sr_f6.measurement",
        "sr_f5.measurement",
        "sr_f4.task_contract",
        "sr_f3_ce.contract",
        "srf5_ref.oracle",
        "srf5_ref.measurement",
        "srf6_ref.core",
        "adapter.training",
    ):
        module = importlib.import_module(name)
        path = Path(module.__file__).resolve()
        pinned = native / (name.replace(".", "/") + ".py")
        if pinned.is_file():
            require(path.read_bytes() == pinned.read_bytes(), f"Native scorer mismatch {name}")
        else:
            require(path.is_relative_to(BUNDLE), f"Non-bundle {name}")
        modules.append(module)
    result = {
        m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in modules
    }
    result["gemma_oracle"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return result


def _required(case):
    task, gold = case["task"], case["gold"]
    if case["task_name"] == "B_VALUES":
        label = "Beta" if case["authority"] == "chart" else "ReportBeta"
        return {label: gold["bindings"]}
    world = task["world"]
    return {
        "Alpha": dict(zip(world["categories"], world["series"]["Alpha"], strict=True)),
        "Beta": gold["bindings"],
    }


def _evidence(case, text, json_valid):
    # Keep readable values even when other fields invalidate the certificate. Never
    # count duplicates as missing or as successful observations.
    import task_b_core
    from sr_f6 import measurement

    parser = measurement if case["task_name"] == "A_TIES" else task_b_core
    obj = (
        (
            measurement.parse(text)["object"]
            if parser is measurement
            else task_b_core.parse_object(text)
        )
        if json_valid
        else {}
    )
    entries = obj.get("evidence")
    cells = defaultdict(list)
    if isinstance(entries, list):
        for entry in entries:
            if (
                isinstance(entry, dict)
                and isinstance(entry.get("series"), str)
                and isinstance(entry.get("category"), str)
            ):
                cells[entry["series"], entry["category"]].append(entry.get("value"))
    by_series = {}
    for series, required in _required(case).items():
        missing, invalid, wrong = [], [], []
        for name, value in required.items():
            observed = cells[series, name]
            if not observed:
                missing.append(name)
            elif len(observed) != 1:
                invalid.append(name)
            else:
                try:
                    if parser.exact(observed[0]) != parser.exact(value):
                        wrong.append(name)
                except (ValueError, TypeError, ArithmeticError):
                    invalid.append(name)
        reported = len(required) - len(missing)
        by_series[series] = dict(
            required=len(required),
            reported=reported,
            correct=reported - len(invalid) - len(wrong),
            missing=missing,
            invalid=invalid,
            wrong=wrong,
        )
    return dict(
        evidence_parseable=isinstance(entries, list),
        evidence_units=by_series,
        answer_denominator=Fraction(case["gold"]["answer"]).denominator,
    )


def score(case, raw, draw):
    """Run precisely the production scorer followed by its final-field classifier."""
    private = case["private_case"]
    require(type(draw) is int and 0 <= draw < 8, "Invalid draw")
    text, finish = raw["full_text"], raw["finish_reason"]
    result = scorer.score_response(text, private, finish, bundle=BUNDLE)
    result.update(evaluate.classify(private, text, finish, result))
    # The A scorer omits certificate fields on malformed objects.
    result.setdefault("certificate_sufficient", None)
    result.setdefault("certificate_truth", None)
    result.update(_evidence(private, text, result["json_valid"]))
    return result


def _fixture(private):
    """CPU-only positive control from frozen fields. Never saved as a response."""
    gold = private["gold"]
    return dict(
        evidence=[
            dict(series=s, category=c, value=int(v))
            for s, group in _required(private).items()
            for c, v in group.items()
        ],
        selected=gold["selected"],
        bindings=[dict(category=c, operand=int(v)) for c, v in gold["bindings"].items()],
        aggregate=private["task"]["query"]["aggregate"],
        answer=gold["answer"],
    )


def regression(pairs):
    """Run before sampling. All fixtures remain on CPU, outside the pilot ledger."""
    sources = source_hashes()
    from adapter.training import native_j_advantages

    kit = Path(os.environ.get("SR_GEMMA_KIT", "."))
    with (kit / "locked/data/pilot.jsonl").open(encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream]
    require(len(rows) == 166 and len(pairs) == 2, "Unexpected oracle panel")
    results = {}

    def check(name, case, text, finish="balanced", **expected):
        actual = score(case, dict(full_text=text, finish_reason=finish), 0)
        values = {k: actual[k] for k in expected}
        require(values == expected, f"Native regression {name}: {values} != {expected}")
        results[name] = values

    for i, case in enumerate(pairs):
        raw = case["raw"]
        require(case["expected"]["J_train"] == i, "Unexpected historical B regression")
        check(raw["request_id"], case, raw["full_text"], raw["finish_reason"], **case["expected"])

    # Exercise every pilot question with its own oracle, including P and E.
    for row in rows:
        private = row["private_case"]
        require(
            row["task"] == {"A_TIES": "A", "B_VALUES": "B"}[private["task_name"]]
            and row["authority"] == ("C" if private["authority"] == "chart" else "X"),
            f"Authority mismatch: {row['key']}",
        )
        source = row["authority"] if row.get("variant", "D") == "D" else "equivalent"
        check(
            row["key"],
            row,
            json.dumps(_fixture(private)),
            J_train=1,
            J_eval=1,
            c_strict=1,
            source=source,
            S=1,
            B=1,
            A=1,
            certificate_sufficient=1,
        )

    for task in "AB":
        row = next(
            r for r in rows if r["task"] == task and r["block"] == "DEV" and r["authority"] == "C"
        )
        other = next(r for r in rows if r["root_id"] == row["root_id"] and r["authority"] == "X")
        obj = _fixture(row["private_case"])
        text = json.dumps(obj)
        check(task + "_wrong_source", other, text, source="C", c_strict=0, J_train=0)
        check(task + "_eos", row, text, "eos", J_train=0, J_eval=1, c_strict=1)
        check(task + "_length", row, text, "length", J_train=0, J_eval=0, S=None, B=None)
        check(
            task + "_insufficient",
            row,
            json.dumps(dict(obj, evidence=[])),
            J_train=0,
            c_strict=1,
            certificate_sufficient=0,
        )
        for kind, bad in (
            ("syntax", text[:-1]),
            ("duplicate", '{"answer":1,' + text[1:]),
            ("nonfinite", '{"answer":NaN}'),
        ):
            check(task + "_" + kind, row, bad, json_valid=0, c_strict=0, J_train=0, J_eval=0)

    same = [native_j_advantages([j] * 8) for j in (0, 1)]
    require(same == [[0.0] * 8] * 2, "Native all-equal advantage is nonzero")
    return dict(
        cpu_only=True,
        sources=sources,
        passed=len(results),
        checks=results,
        all_equal_advantages=same,
    )
