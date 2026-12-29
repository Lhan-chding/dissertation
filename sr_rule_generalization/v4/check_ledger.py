"""Verify canonical JSON, including tuple-valued native routing sizes, without writing responses."""

import hashlib
import json
from pathlib import Path


def canonical(row):
    return json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False)


def check_rows(path, items):
    expected = "".join(canonical(row) + "\n" for row in items).encode()
    if path.read_bytes() != expected:
        raise ValueError("ledger changed")


def check_traces(root):
    import torch

    targets = (root / "kit/targets_private.jsonl").read_text().splitlines()
    pilot = root / "pilot"
    rows = []
    tuples = 0
    for item in targets:
        key = json.loads(item)["key"]
        part = json.loads((pilot / "parts" / (key + ".json")).read_text())
        trace = pilot / "traces" / (key + ".pt")
        summary = json.loads(trace.with_suffix(".json").read_text())
        with trace.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != summary["sha256"]:
                raise ValueError("trace changed")
        raw = torch.load(trace, map_location="cpu", weights_only=True)
        for i, (origin, row) in enumerate(zip(raw["rows"], part["items"], strict=True)):
            if (row["key"], row["draw"]) != (key, i) or canonical(origin) != canonical(row["r"]):
                raise ValueError("native row mismatch")
            tuples += int(
                all(
                    isinstance(origin[k]["size"], tuple) for k in ("input_routing", "image_routing")
                )
            )
            rows.append(row)
    if len(targets) != 88 or len(rows) != 200 or len({(r["key"], r["draw"]) for r in rows}) != 200:
        raise ValueError("incomplete panel")
    path = pilot / "records.jsonl"
    check_rows(path, rows)
    print(
        json.dumps(
            dict(
                requests=len(targets),
                draws=len(rows),
                native_tuple_sizes=tuples,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                native_matches=True,
                canonical_bytes_match=True,
            )
        )
    )


if __name__ == "__main__":
    check_traces(Path("G4"))
