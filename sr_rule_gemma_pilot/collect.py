"""Verify committed positions and copy compact evidence to a fresh return directory."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

from sr_rule_feedback.common import read, require, save, sha


def table(path, rows):
    if rows:
        with path.open("x", newline="", encoding="utf8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def artifact(path):
    return dict(
        path=str(path),
        bytes=path.stat().st_size,
        sha256=sha(path),
        retrieve=f"scp eee-cluster:{path} ./",
    )


def copy_relevant(root, out):
    for folder, patterns in (
        ("logs", ["*.log", "*.json", "*.sha256", "*.txt", "*.csv"]),
        ("sr_rule_gemma_pilot", ["*.py", "*.md", "*.sh"]),
        ("prepared", ["*.json", "*.jsonl"]),
        ("kit", ["*.md", "SHA256SUMS", "tools/*.py", "config/*", "checks/qwen_reference/*"]),
        ("snapshot", ["*.json", "*.jinja"]),
        (
            "pilot",
            [
                "*.json",
                "*.jsonl",
                "traces/*.json",
                "U_*/*.json",
                "U_*/*.jsonl",
                ".U_*/*.json",
                ".U_*/*.jsonl",
                "audit_*/errors.json",
            ],
        ),
    ):
        for pattern in patterns:
            for file in sorted((root / folder).glob(pattern)):
                if file.name == "tokenizer.json":
                    continue
                require(not file.is_symlink() and file.is_file(), "Nonregular evidence")
                target = out / file.relative_to(root)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(file, target)


def collect(audit, out):
    from locked import BASE, MODEL, pilot
    from pilot import check

    from sr_rule_gemma_pilot import oracle

    root = BASE.parent
    work = root / "pilot"
    require(audit.parent == work and audit.name.startswith("audit_"), "Unknown pilot audit")
    out.mkdir(exist_ok=False)
    rows, jobs = pilot()
    meta = {d["key"]: d for d in rows}
    frozen = read(work / "frozen.json")
    protocol = read(work / "protocol.json")
    for name, expected in protocol["code"].items():
        if name.endswith((".py", ".sh")):
            require(sha(Path(__file__).with_name(name)) == expected, "Modified pilot bridge")
    raw = [json.loads(line) for line in (audit / "records.jsonl").read_text().splitlines()]
    check(raw, MODEL, frozen["identity"]["g0_sha256"])
    items = {(r["key"], r["draw"]): r for r in raw}
    costs = []
    traces = []
    n = 0
    for job in jobs:
        key = job["key"]
        part = work / f"parts/{key}.json"
        if not part.exists():
            continue
        v = read(part)
        require(v["identity"] == frozen["identity"] and len(v["items"]) == job["n"], "Part drift")
        timing = read(work / f"traces/{key}.json")
        trace = artifact(work / f"traces/{key}.pt")
        require(
            trace["sha256"] == timing["sha256"]
            and timing["visual_calls"] > 0
            and not timing["processors"],
            "Trace drift",
        )
        traces.append(trace)
        for i, item in enumerate(v["items"]):
            require(
                item == items[key, i]
                and item["s"]
                == json.loads(json.dumps(oracle.score(meta[key], item["r"], i), allow_nan=False)),
                "Rescore failed",
            )
            n += 1
        costs.append(
            dict(
                task=meta[key]["task"],
                phase=job["phase"],
                key=key,
                draws=job["n"],
                tokens=sum(x["r"]["completion_token_count"] for x in v["items"]),
                wrapper_seconds=v["seconds"],
                **{
                    k: timing[k]
                    for k in (
                        "generate_seconds",
                        "seconds",
                        "peak_GiB",
                        "reserved_GiB",
                        "visual_calls",
                    )
                },
            )
        )
    require(n == len(raw), "Audit and parts differ")
    for t in "AB":
        groups = [
            read(work / f"parts/{r['key']}.json")
            for r in costs
            if r["task"] == t and r["phase"] == "G"
        ]
        folder = work / f"U_{t}"
        if folder.is_dir():
            commit = read(folder / "COMMIT.json")
            require(
                commit["identity"] == frozen["identity"]
                and commit["step"] == 1
                and all(sha(folder / k) == h for k, h in commit["files"].items()),
                "Update evidence changed",
            )
            traces.append(artifact(folder / "state.pt"))
        elif len(groups) == 16:
            from sr_rule_gemma_pilot.step import audit_masks

            masks = out / f"mask_only_{t}"
            masks.mkdir()
            audit_masks(t, groups, masks)
    for path in (
        work / "g0.pt",
        root / "kit.zip",
        root / "snapshot/tokenizer.json",
        root / "snapshot/model.safetensors",
    ):
        row = artifact(path)
        if path.parent.name == "snapshot":
            require(protocol["files"][path.name] == row["sha256"], "Snapshot drift")
        traces.append(row)
    table(out / "ARTIFACTS.csv", traces)
    table(out / "requests.csv", costs)
    copy_relevant(root, out)
    for name in ("tech.json", "errors.json", "records.jsonl"):
        shutil.copyfile(audit / name, out / name)
    shutil.copytree(audit / "review", out / "review")
    save(
        out / "verification.json",
        dict(
            rescored=n,
            requests=len(costs),
            audit=str(audit),
            phases=Counter(j["phase"] for j in costs),
            tokens=sum(j["tokens"] for j in costs),
        ),
    )
    subprocess.run(
        [sys.executable, "-m", "sr_rule_gemma_pilot.diagnostics", str(BASE), str(out)], check=True
    )
    for workers in (1, 6, 7):
        name = "COST.csv" if workers == 1 else f"COST_{workers}_workers.csv"
        with (out / name).open("x") as f:
            subprocess.run(
                [
                    sys.executable,
                    str(BASE / "tools/budget.py"),
                    str(out / "review/pilot_summary.json"),
                    "--workers",
                    str(workers),
                ],
                stdout=f,
                check=True,
            )
    print("Rescored", n, "answers and verified", len(traces), "artifacts", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    collect(args.audit.resolve(), args.out.resolve())
