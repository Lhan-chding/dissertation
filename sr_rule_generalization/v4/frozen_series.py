"""Validate the one already registered candidate against L, G4 and the CPU tokenization."""

import hashlib
import json


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(parent, targets, candidate, previous):
    if not (len(parent) == len(targets) == len(candidate) == len(previous) == 88):
        raise ValueError("request count")
    for ref, row, frozen, prior in zip(parent, targets, candidate, previous, strict=True):
        for source in (ref, prior):
            if {**source, "prompt": row["prompt"], "old_input_id": row["old_input_id"]} != row:
                raise ValueError("non-prompt change")
        if (
            row["key"] != frozen["key"]
            or row["prompt"] != frozen["prompt"]
            or row["image_sha256"] != frozen["image"]
            or hashlib.sha256(row["prompt"].encode()).hexdigest() != frozen["sha256"]
        ):
            raise ValueError("public input drift")


def registered(work, parent, targets):
    old = work.parent / "sr_rule_prompt_dev_v4_20261229"
    path = work / "series_fix_inputs.jsonl"
    prev = old / "G4/kit/targets_private.jsonl"
    cpu = old / "candidate/cpu.json"
    expected = [
        (path, "69187402e08d0f6f2f852b74a09390efcb483b606b8613ddc12d731e64dc2913"),
        (prev, "05ae3333d97f913f5dac74f17c8324adb5b984c8deea2f83eeb652b9eb76d380"),
        (cpu, "293a1c6f45a156fbaabace3cadf9a765e4d8fd060ad909c07d46ca94836520f1"),
    ]
    for f, h in expected:
        if sha(f) != h:
            raise ValueError(f"registration drift {f.name}")
    check(
        parent,
        targets,
        list(map(json.loads, path.read_text().splitlines())),
        list(map(json.loads, prev.read_text().splitlines())),
    )
    return json.loads(cpu.read_text())["requests"]


def check_preflight(folder, baseline):
    current = json.loads((folder / "logs/preflight.json").read_text())
    if current["regression"]["passed"] != 182 or current["inputs"] != {
        k: x["trace"] for k, x in baseline.items()
    }:
        raise ValueError("processor or score regression drift")
