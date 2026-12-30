"""Public, source-specific inference repair. Never inspect a generation to choose a prompt."""

import hashlib
import json
from pathlib import Path

if __package__:
    from .source import route
else:
    from source import route

SOURCE = "69187402e08d0f6f2f852b74a09390efcb483b606b8613ddc12d731e64dc2913"


def repair(prompt):
    revised = route(prompt)
    last = prompt.splitlines()[-1]
    if last == "Active source for every field: CHART":
        return prompt
    if last == "Active source for every field: REPORT":
        return revised
    raise ValueError("missing source instruction")


def manifest(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SOURCE:
        raise ValueError("unknown public panel")
    data = [json.loads(line) for line in path.read_text().splitlines()]
    result = []
    for item in data:
        original = item["prompt"]
        fixed = repair(original)
        result.append(
            dict(
                key=item["key"],
                image=item["image"],
                prompt=fixed,
                sha256=hashlib.sha256(fixed.encode()).hexdigest(),
                source_version="G4F" if original == fixed else "G5",
            )
        )
    if len(result) != 88 or len({r["key"] for r in result}) != 88:
        raise ValueError("missing request")
    return result


if __name__ == "__main__":
    import sys

    for job in manifest(Path(sys.argv[1])):
        print(json.dumps(job, ensure_ascii=False, sort_keys=True))
