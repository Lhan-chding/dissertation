"""One CPU pass over fixed assets. No model loading in the queue controller."""

import json
import platform
import subprocess
import sys
from importlib.metadata import version

from .common import BUNDLE, OLD, PLAN, RUN, read, require, save, sha


def calibration():
    from sr_rule_mechanism.runtime import data, data_checks, scorer

    tests = data_checks.run(BUNDLE)
    b = data.modules(BUNDLE).b
    for auth, other in (("chart", "report"), ("report", "chart")):
        slot = dict(
            world_seed=9218,
            k=3,
            aggregate="sum",
            planned_conflict=True,
            direction="report_higher",
            root_id="SRRF_CAL_B",
        )
        case = data.build_b_case(BUNDLE, slot, authority=auth)
        task = case["task"]
        original = b.oracle_response(task)
        wrong = b.oracle_response(task, binding_source=other)
        mixed = b.oracle_response(task)
        mixed["bindings"][0] = wrong["bindings"][0]

        def score(obj, finish="balanced", target=case):
            return scorer.score_response(json.dumps(obj), target, finish)

        require(score(original)["J"] == 1 and score(wrong)["B"] == 0, "B source")
        require(score(mixed)["source_class"] == "mixed" and not score(mixed)["B"], "B mixed")
        require(not score(original, "length")["J_eval"], "Truncation")
        require(not score(dict(original, evidence=original["evidence"][1:]))["J"], "B insufficient")
        original["evidence"][0]["value"] = 999
        require(not score(original)["J"], "B false evidence")
        for text in ('{"answer":1,"answer":2}', '{"answer":Infinity}'):
            result = scorer.score_response(text, case)
            require(not result["J"] and not result["c_known"], "B malformed")
    return dict(tests, b_conflict_authorities=2, mixed=True, truncated=True)


def main():
    marker = RUN / "ASSETS.json"
    if marker.exists():
        return
    from sr_rule_mechanism.runtime import backend, registration

    subprocess.run([sys.executable, "-B", "tools/preflight.py"], cwd=PLAN, check=True)
    legacy = read(OLD / "resolved_bindings.json")
    require(
        sha(OLD / "resolved_bindings.json") == read(OLD / "DESIGN_FREEZE.json")["bindings_sha256"],
        "Historical binding mismatch",
    )
    native = backend.native_source(BUNDLE, legacy.get("native_src"))
    # Run registration in a clean interpreter. Its locked modules must not shadow the scorer.
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            registration.__name__,
            "--bundle",
            str(BUNDLE),
            "--run",
            str(RUN),
        ],
        check=True,
    )
    live = read(RUN / "resolved_bindings.json")
    require(
        live["start_mode"] == "CANONICAL_R24"
        and live["starts"] == legacy["starts"]
        and live["snapshot"] == "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
        and live["base_files"] == legacy["base_files"],
        "Wrong production lineage",
    )
    save(
        marker,
        dict(
            status="PASS",
            native_src=str(native),
            python=platform.python_version(),
            packages={p: version(p) for p in ("torch", "numpy", "transformers", "peft", "Pillow")},
            calibration=calibration(),
            starts=live["starts"],
            snapshot=live["snapshot"],
            plan=sha(PLAN / "SHA256SUMS"),
        ),
        immutable=True,
    )


if __name__ == "__main__":
    main()
