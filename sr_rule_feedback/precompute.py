"""CPU work during GPU queueing. Exercise the actual joins used in training and interventions."""

import subprocess
import sys

from . import evaluate, inputs, mechanism, train
from .common import BUNDLE, RUN, read, records, require, save


def exercise():
    from sr_rule_mechanism.runtime import data

    data.modules(BUNDLE)
    proofs = {}
    for spec in records("runs"):
        start = int(spec["from_step"])
        if start == 24:
            continue
        name = spec["run_id"]
        groups = inputs.training_groups(name, start + 1)
        path = train._old_path(spec["task"], spec["parent"], spec["from_arm"] if start else "M50")
        marker = train._marker(path, start)
        endpoint = {k: marker[k] for k in ("policy_sha256", "reference_sha256")}
        hits = train._reuse(groups, endpoint, spec)
        for slot, batch in hits.items():
            group = groups[slot]
            scores = []
            for i, raw in enumerate(batch):
                train._validate_draw(group, i, raw)
                score = train._score(raw, group, BUNDLE)
                score.update(
                    evaluate.classify(
                        group["private_case"], raw["full_text"], raw["finish_reason"], score
                    )
                )
                scores.append(score)
            train.summarize(group, scores)
        proofs[name] = 8 * len(hits)
    require(len(proofs) == 42, "continuation budget")
    print("First-batch cache eligibility", sum(proofs.values()), flush=True)
    manifest = read(RUN / "mechanism/manifest.json")
    ref = mechanism._reference()
    anchors = {}
    for row in records("e1"):
        if row["branch"] != "TRUE":
            continue
        tag = row["tag"].removesuffix("_TRUE")
        directory = train._old_path(row["task"], row["parent"], "M50")
        groups, raw, scores, summaries = train.batch(directory, int(row["batch"]), BUNDLE)
        labels = [
            evaluate.classify(
                groups[i // 8]["private_case"], r["full_text"], r["finish_reason"], scores[i]
            )["source"]
            for i, r in enumerate(raw)
        ]
        branches = [
            r for r in records("e1") if r["tag"].startswith(tag + "_") and r["branch"] != "PRE"
        ]
        for branch in branches:
            used, _ = mechanism.transform(
                branch, summaries, labels, ref, manifest["anchors"][tag]["permutations"]
            )
            if branch["branch"] == "TRUE":
                require(
                    list(used) == [a for s in summaries for a in s["advantage_effective"]],
                    "TRUE credit differs",
                )
        anchors[tag] = len(branches)
    save(
        RUN / "CPU_JOINS.json",
        dict(status="PASS", cache_eligible=proofs, transform_counts=anchors),
        immutable=True,
    )


if __name__ == "__main__":
    if not (RUN / "CPU_JOINS.json").exists():
        exercise()
    for module, args in (("behavior", ["--partial"]), ("process", ["--workers", "4"])):
        subprocess.run(
            [sys.executable, "-B", "-m", "sr_rule_feedback." + module, *args], check=True
        )
