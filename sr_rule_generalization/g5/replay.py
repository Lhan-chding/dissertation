"""Read-only prompt cache lookup for the report-specific patch. No training export."""

import argparse
import sys
from pathlib import Path

from sr_rule_generalization.g4u import readout as r
from sr_rule_generalization.g5.compare import delta, metrics, prompt_pairs
from sr_rule_generalization.g5.report_only import manifest


def run(parent, trial, public, private, out):
    requests = manifest(parent / "series_fix_inputs.jsonl")
    r.need(
        requests == r.rows(public)
        and r.sha(public) == "79cdfe23c4c6ef47de65816b6d1f769ddd7869c7dc61b28651296f652a9a22b5",
        "scope",
    )
    inputs = {t["key"]: t for t in requests}
    r.need(
        r.sha(private) == "6a10612c74ed3ee7994b10ed0c7826ff23d85fcb632e2f25fe642fdc5222ac7c",
        "frozen cases",
    )
    meta = {t["key"]: t for t in r.rows(private) if t["task"] == "B"}
    pin = r.load(parent / "pilot/protocol.json")["plan"]["code"]
    for filename in ("plan.py", "audit.py"):
        r.need(r.sha(parent / "native" / filename) == pin[filename], "audit pin")
    sys.path.insert(0, str(parent / "native"))
    from audit import assess
    from plan import save

    cases = [
        dict(
            meta[t["key"].replace(".ONLY.", ".DEV.")],
            key=t["key"],
            image_sha256=t["image"],
            prompt=t["prompt"],
        )
        for t in requests
    ]
    cells = {t["key"]: t["authority"] + t.get("variant", "D") for t in cases}
    out.mkdir(exist_ok=False)
    panels = {}
    index = []
    summary = {}
    done = r.load(parent / "done.json")
    for phase, folder, prior in (("pre", "pilot", r.BASE), ("post", "post", done["records"])):
        old = parent / folder / "records.jsonl"
        new = trial / phase / "pilot/records.jsonl"
        receipt = r.load(trial / phase / "done.json")
        r.need(
            r.sha(old) == prior and r.sha(new) == receipt["records"] and receipt["updates"] == 0,
            "source ledger",
        )
        a, b = r.keyed(r.rows(old), 200), r.keyed(r.rows(new), 200)
        r.need(a.keys() == b.keys(), "coverage")
        hits = []
        for k, x in a.items():
            key, draw = k
            request = inputs[key]
            y = b[k]
            version = request["source_version"]
            hit = {"G4F": x, "G5": y}[version]
            raw = hit["r"]
            r.need(
                raw["prompt"] == request["prompt"]
                and raw["model_input"]["image_sha256"] == request["image"]
                and raw["policy_sha256"] == receipt["policy"],
                "cache mismatch",
            )
            hits.append(hit)
            index.append(
                dict(
                    endpoint=phase,
                    key=key,
                    draw=draw,
                    source_version=version,
                    prompt=request["sha256"],
                    job=raw["job_id"],
                    trace=raw["trace_file"],
                )
            )
            z = prompt_pairs(x, y, cells[key])
            if phase == "pre":
                panels[k] = {
                    f: z[f] for f in ("key", "draw", "block", "cell", "operation", "image")
                }
            for tag, entry, item in (
                ("base", "original", x),
                ("fixed", {"G4F": "original", "G5": "repaired"}[version], hit),
            ):
                panels[k][phase + tag] = z[entry]
                panels[k][phase + tag + "_text"] = item["r"]["full_text"]
        audit = assess("L", cases, hits)
        audit.update(stage="report_only_cache", endpoint=phase, updates=0, offline=True)
        save(out / (phase + "_audit.json"), audit)
        print(phase, audit["signal"], audit["G_total"], audit["by_cell"]["G_XD"]["c"])
    r.table(out / "provenance.csv", index)
    for name, left, right in [
        ("pre", "prebase", "prefixed"),
        ("post", "postbase", "postfixed"),
        ("step", "prefixed", "postfixed"),
    ]:
        data = delta(panels.values(), left, right)
        summary[name] = metrics(data)
        r.table(out / (name + ".csv"), data)
        r.table(out / (name + "_pairs.csv"), r.dev_pairs(data))
        print(
            name,
            summary[name]["pairs"],
            {
                s: [
                    summary[name][s][c]
                    for c in ("pre_c", "post_c", "pre_J", "post_J", "switch_gain", "switch_loss")
                ]
                for s in ("CD", "XD", "dev", "all")
            },
        )
    save(out / "summary.json", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("parent", "trial", "public", "private", "out"):
        parser.add_argument("--" + arg, type=Path, required=True)
    run(**vars(parser.parse_args()))
