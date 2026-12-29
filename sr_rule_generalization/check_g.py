"""Check return artifacts, report observed timings and project sampling only."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path


def require(test, context):
    if not test:
        raise ValueError(context)


def read(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            yield json.loads(line)


def table(path, items):
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=list(items[0]))
        writer.writeheader()
        writer.writerows(items)


def verify(g, dest):
    pilot = g / "pilot"
    identity = read(pilot / "frozen.json")["identity"]
    protocol = read(pilot / "protocol.json")
    summary = read(g / "review/pilot_summary.json")
    with (g / "requests.csv").open() as f:
        requests = list(csv.DictReader(f))
    q = {x["key"]: x for x in requests}
    actual = set()
    image_tokens = Counter()
    token_count = Counter()
    for item in rows(g / "records.jsonl"):
        key = item["key"]
        r = item["r"]
        logical = key, item["draw"]
        cfg = r["sampling_parameters"]
        require(
            logical not in actual
            and item["g0_sha256"] == identity["g0_sha256"]
            and r["protocol_sha256"] == identity["protocol_sha256"]
            and r["reference_sha256"] == r["policy_sha256"] == protocol["adapter"]
            and not r["technical_validation_errors"]
            and r["group_size"] == int(q[key]["draws"])
            and r["image_routing"]["prefix_once"]
            and r["prefill"] == "{"
            and r["image_routing"]["image_token_count"] > 0
            and r["completion_token_count"] == len(r["tokens"]) == len(r["sampler_logprobs"])
            and all(map(math.isfinite, r["sampler_logprobs"]))
            and cfg["max_new_tokens"] == 1536
            and cfg["do_sample"]
            and cfg["top_k"] == 0
            and cfg["temperature"] == cfg["top_p"] == cfg["repetition_penalty"] == 1,
            logical,
        )
        actual.add(logical)
        image_tokens[r["image_routing"]["image_token_count"]] += 1
        token_count[key] += r["completion_token_count"]
    require(
        len(q) == len(requests) == 166
        and len(actual) == summary["observed"] == summary["planned"] == 432
        and actual == {(k, i) for k, r in q.items() for i in range(int(r["draws"]))}
        and all(int(x["tokens"]) == token_count[k] for k, x in q.items()),
        "Pilot positions or tokens",
    )
    scored = [x for f in pilot.glob("scoring_*.jsonl") for x in rows(f)]
    times = {(x["key"], x["draw"]): x["seconds"] for x in scored}
    require(len(scored) == len(times) and set(times) == actual, "Scoring ledger")
    observed, proxy, masks = [], [], []
    for task in "AB":
        seconds = Counter()
        for phase in ("D0", "D1", "G", "P"):
            group = [x for x in requests if x["task"] == task and x["phase"] == phase]
            if not group:
                continue
            elapsed = sum(float(x["wrapper_seconds"]) for x in group)
            seconds[phase] = elapsed
            observed.append(
                dict(
                    task=task,
                    phase=phase,
                    requests=len(group),
                    draws=sum(int(x["draws"]) for x in group),
                    tokens=sum(int(x["tokens"]) for x in group),
                    generate_seconds=sum(float(x["generate_seconds"]) for x in group),
                    wrapper_seconds=elapsed,
                    scoring_seconds=sum(
                        times[x["key"], i] for x in group for i in range(int(x["draws"]))
                    ),
                    peak_GiB=max(float(x["peak_GiB"]) for x in group),
                    reserved_GiB=max(float(x["reserved_GiB"]) for x in group),
                )
            )
        # DEV has 64 one-draw calls, each future endpoint would need 512.
        # First-step trajectories could be reused only with identical signatures.
        dev = seconds["D0"] + seconds["D1"]
        for reuse in (0, 2):
            train = (48 - reuse) * seconds["G"]
            evaluate = 3 * 8 * dev
            proxy.append(
                dict(
                    task=task,
                    reused_first_batches=reuse,
                    G16_seconds=seconds["G"],
                    dev64_seconds=dev,
                    train_sampling_hours=train / 3600,
                    eval_sampling_hours=evaluate / 3600,
                    total_sampling_hours=(train + evaluate) / 3600,
                    ideal_two_gpu_hours_elapsed=(train + evaluate) / 2 / 3600,
                    update_hours="UNMEASURED",
                )
            )
        location = pilot / ("U_" + task)
        if not location.exists():
            location = g / ("mask_only_" + task)
        source = list(rows(location / "MASKS.jsonl"))
        require(
            len(source) == 48
            and {(m["arm"], m["slot"]) for m in source}
            == {(a, i) for a in ("M50", "MZERO_L", "F33") for i in range(16)},
            task,
        )
        for m in source:
            require(
                m["kl_keep"] == 1
                and m["policy_keep"] in (0, 1)
                and len(m["J_train"]) == len(m["A_raw"]) == len(m["A_used"]) == 8
                and all(
                    x * m["policy_keep"] == y for x, y in zip(m["A_raw"], m["A_used"], strict=True)
                ),
                "Credit mask",
            )
        for arm in sorted({m["arm"] for m in source}):
            block = [m for m in source if m["arm"] == arm]
            masks.append(
                dict(
                    task=task,
                    arm=arm,
                    groups=len(block),
                    policy_open=sum(m["policy_keep"] for m in block),
                    kl_open=sum(m["kl_keep"] for m in block),
                    nonzero_groups=sum(any(m["A_used"]) for m in block),
                )
            )
    dest.mkdir()
    table(dest / "actual_sampling.csv", observed)
    table(dest / "sampling_proxy.csv", proxy)
    table(dest / "mask_counts.csv", masks)
    print(
        dict(
            answers=len(actual), tokens=sum(token_count.values()), visual_tokens=dict(image_tokens)
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("g", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    verify(args.g, args.dest)
