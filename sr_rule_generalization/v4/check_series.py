"""CPU preflight over every candidate series correction. No model generation or rescoring."""

import hashlib
import json
from pathlib import Path

import series_fix


def check(old, new, key):
    expected = "Beta" if "values in the chart." in old else "ReportBeta"
    baseline = series_fix.cues.chart(old)
    exact = (
        baseline.replace('"series":"S"', f'"series":"{expected}"')
        .replace(" Set S to Beta.", "")
        .replace(" Set S to ReportBeta in REPORT mode.", "")
    )
    if new != exact or (".ONLY." in key) != ("REPORT BETA:" not in new):
        raise ValueError("unexpected change beyond the active series")
    return expected


if __name__ == "__main__":
    import locked
    from plan import verify

    from sr_rule_gemma_pilot.preflight import SNAP, AutoProcessor, encode

    root = Path.cwd()
    parent, targets = verify(root.parent / "sr_rule_G3_dev_20261229/L")
    if parent["kit"] != "1ed0199dcc471ed71d36962ec294a5c888f0df3432ed6ea0f0f5b658e76653a3":
        raise ValueError("wrong panel")
    proc = AutoProcessor.from_pretrained(SNAP, local_files_only=True)
    report = {}
    for item in targets:
        key = item["key"]
        public = locked.public(item)
        prompt = series_fix.chart(public["prompt"])
        name = check(public["prompt"], prompt, key)
        _, trace = encode(proc, dict(public, prompt=prompt))
        report[key] = dict(
            series=name,
            sha256=hashlib.sha256(prompt.encode()).hexdigest(),
            image=item["image_sha256"],
            trace=trace,
        )
    if len(report) != 88:
        raise ValueError("incomplete candidate inputs")
    with (root / "candidate" / "cpu.json").open("x") as out:
        json.dump(dict(requests=report, generated=0, updates=0), out, sort_keys=True)
