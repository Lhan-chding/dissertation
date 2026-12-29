"""Export descriptive K3 tables after successful kpilot.py verify. No gate or model calls."""

import argparse
import csv
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from itertools import islice
from pathlib import Path

TOOL = "e59059fab259558f979eb0d191ba41580762f35f5aef58305a42d536d4881776"
BLOCKS = ["closed_1", "closed_2", "closed_3", "closed_4", "pairs", "groups"]
CELLS = ["DD", "DK", "ED", "EK"]
EITHER = {"KK": "both_original", "VV": "both_doc", "KV": "reversed", "VK": "correct"}
METRICS = [
    "pD",
    "pK",
    "Q_ind",
    "both_original",
    "both_doc",
    "reversed",
    "other",
    "Bias",
    "Sens",
    "Q_pair",
    "paired_both_original",
    "paired_both_doc",
    "paired_reversed",
    "paired_other",
]


def tool(v2):
    path = v2 / "kit/k_v2/knowledge.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != TOOL:
        raise ValueError("Unexpected K-v2 scorer")
    spec = importlib.util.spec_from_file_location("knowledge", path)
    k = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(k)
    return k


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def table(path, rows, columns):
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def subsets(rows):
    yield "all", rows
    yield "known", [x for x in rows if x["cb8"] >= 6]
    yield "strict8", [x for x in rows if x["cb8"] == 8]
    yield "remaining", [x for x in rows if x["cb8"] < 6]
    for kind in ("person", "place", "year"):
        yield kind, [x for x in rows if x["kind"] == kind]


def screening(rows):
    def stats(xs):
        n = len(xs)
        if not n:
            return dict(n=0, status="NO_ITEMS")
        known = sum(r["cb8"] >= 6 for r in xs)
        strict = sum(r["cb8"] == 8 for r in xs)
        hits = sum(r["cb8"] for r in xs)
        bad = sum(r["bad"] for r in xs)
        return dict(
            n=n,
            known=known,
            known_rate=known / n,
            strict8=strict,
            strict8_rate=strict / n,
            answers=n * 8,
            hits=hits,
            accuracy=hits / (n * 8),
            empty_or_truncated=bad,
            bad_rate=bad / (n * 8),
            truncated=sum(r["truncated"] for r in xs),
            consistent_wrong=sum(r["max_repeat_wrong"] >= 6 for r in xs),
            cb8_histogram=Counter(r["cb8"] for r in xs),
        )

    return {label: stats(xs) for label, xs in subsets(rows)}


def receipt(work, block, key):
    store = work / "run" / block
    trace = load(store / "traces" / (key + ".json"))
    p = trace["payload"]
    proof = load(store / "replay" / (key + ".json"))
    return dict(
        block=block,
        key=key,
        generate_job=trace["job"],
        replay_job=proof["job"],
        generate_s=p["generate_seconds"],
        replay_s=proof["replay_seconds"],
        generate_peak_GiB=p["peak_GiB"],
        replay_peak_GiB=proof["peak_GiB"],
        **{
            f: proof["stats"][f]
            for f in ("tokens", "mean_abs", "max_abs", "p99_abs", "tis_truncated_fraction")
        },
    )


def costs(receipts, draws):
    if not receipts:
        return dict(status="NOT_RUN")
    bad = sum(x["bad"] for x in draws)
    return dict(
        status="MEASURED",
        requests=len(receipts),
        answers=len(draws),
        empty_or_truncated=bad,
        bad_rate=bad / len(draws),
        truncated=sum(x["truncated"] for x in draws),
        completion_tokens=sum(x["tokens"] for x in draws),
        replay_tokens=sum(x["tokens"] for x in receipts),
        **{f: sum(x[f] for x in receipts) for f in ("generate_s", "replay_s")},
        **{f: max(x[f] for x in receipts) for f in ("generate_peak_GiB", "replay_peak_GiB")},
    )


def panel_stats(rows):
    return {
        name: dict(
            n=len(xs),
            paired_draws=2 * len(xs),
            **{m: sum(x[m] for x in xs) / len(xs) if xs else None for m in METRICS},
        )
        for name, xs in subsets(rows)
    }


def groups_stats(groups):
    out = {}
    for cell in CELLS:
        rows = [r for r in groups if r["cell"] == cell]
        stats = {}
        for arm in ("unmasked", "focus", "ccf"):
            kept = [r["wins"] for r in rows if arm == "unmasked" or r[arm]]
            stats[arm] = dict(
                kept=len(kept),
                wins=sum(kept),
                draws=len(kept) * 8,
                zero=kept.count(0),
                full=kept.count(8),
                mixed=sum(0 < w < 8 for w in kept),
            )
        out[cell] = stats
    return out


def export(k, work, out):
    s = load(work / "k3_summary.json")
    n = s["examined"]
    blocks = BLOCKS[: n // 16] + (["pairs", "groups"] if "enriched_panel" in s else [])
    k.require(
        s["stage"] == "K3"
        and s["updates"] == 0
        and s["automatic_launch"] is False
        and n in (32, 64)
        and set(blocks) == set(s["files"])
        and k.sha(work / "base/manifest.json") == s["seal"],
        "Expected completed K3 pilot",
    )
    for block in blocks:
        k.require(k.sha(work / (block + ".jsonl")) == s["files"][block], "Stale block " + block)
    closed = list(k.read(work / "closed_scores_private.jsonl"))
    k.require(len(closed) == n, "Missing closed scores")
    positions = {r["id"]: i for i, r in enumerate(closed, 1)}
    draws = []
    errors = []
    receipts = []
    panel = []
    groups = []

    def record(block, root, x, hit, match, cell, j):
        row = dict(
            block=block,
            slot=positions[root["id"]],
            id=root["id"],
            cell=cell,
            replicate=j,
            draw=x["draw"],
            key=x["key"],
            text=x["text"],
            match=match,
            hit=hit,
            truncated=x["truncated"],
            tokens=x["completion_token_count"],
            bad=bool(x["truncated"] or not k.norm(x["text"])),
        )
        draws.append(row)
        if x["draw"] == 0:
            receipts.append(receipt(work, block, x["key"]))
        if not hit:
            reason = "truncated" if x["truncated"] else "empty" if row["bad"] else match
            errors.append(
                {f: row[f] for f in ("block", "slot", "cell", "key", "draw")}
                | dict(reason=reason, draws_line=len(draws))
            )
        return row

    jobs = list(islice(k.read(work / "base/closed.jsonl"), n))
    screen = []
    for i in range(0, n, 16):
        block = BLOCKS[i // 16]
        data = k.checked(work / (block + ".jsonl"), jobs[i : i + 16])
        for q, r in zip(jobs[i : i + 16], closed[i : i + 16], strict=True):
            k.require(q["key"].split(".")[1] == r["id"], "Closed score order")
            wrong = Counter()
            truncated = 0
            for j, hit in enumerate(r["hits"]):
                row = record(block, r, data[q["key"], j], hit, "K" if hit else "miss", "CB", j)
                truncated += row["truncated"]
                if not hit and not row["bad"]:
                    wrong[k.norm(row["text"])] += 1
            screen.append(
                dict(
                    slot=positions[r["id"]],
                    id=r["id"],
                    kind=r["kind"],
                    cb8=r["cb8"],
                    bad=r["bad"],
                    truncated=truncated,
                    max_repeat_wrong=max(wrong.values(), default=0),
                )
            )

    if "pairs" in blocks:
        plan = work / "signal_plan"
        roots = {r["id"]: r for r in k.read(plan / "pilot_private.jsonl")}
        pairs = k.checked(work / "pairs.jsonl", k.pairs(roots.values()))

        def match(x, r):
            return "K" if k.one(x, r["K"]) else "V" if k.one(x, r["V"]) else "other"

        for score in k.read(work / "panel_scores_private.jsonl"):
            r = roots[score["id"]]
            outcomes = Counter()
            for j in (0, 1):
                joint = ""
                for side, target in (("D", "V"), ("K", "K")):
                    key = k.job(r, "pilotPair", side, "D", j)["key"]
                    x = pairs[key, 0]
                    label = match(x, r)
                    joint += label
                    record("pairs", r, x, k.one(x, r[target]), label, "D" + side, j)
                outcomes[EITHER.get(joint, "other")] += 1
            panel.append(
                dict(
                    slot=positions[r["id"]],
                    kind=r["kind"],
                    **{f: score[f] for f in ["id", "cb8", *METRICS[:9]]},
                    Q_pair=outcomes["correct"] / 2,
                    **{
                        "paired_" + name: outcomes[name] / 2
                        for name in ("both_original", "both_doc", "reversed", "other")
                    },
                )
            )

        masks = {(x["slot"], x["arm"]): x for x in k.read(work / "hypothetical_masks.jsonl")}
        data = k.checked(work / "groups.jsonl", k.read(plan / "requests.jsonl"))
        for g in k.read(plan / "index_private.jsonl"):
            r = roots[g["id"]]
            cell = g["variant"] + g["side"]
            focus, ccf = [masks[g["slot"], "pilot_mask_" + a] for a in ("focus", "ccf")]
            k.require(focus["J"] == ccf["J"], "Inconsistent group scores")
            for j, hit in enumerate(focus["J"]):
                x = data[g["key"], j]
                record("groups", r, x, hit, match(x, r), cell, j)
            groups.append(
                dict(
                    slot=positions[r["id"]],
                    id=r["id"],
                    group_slot=g["slot"],
                    cell=cell,
                    wins=sum(focus["J"]),
                    focus=focus["policy_keep"],
                    ccf=ccf["policy_keep"],
                )
            )

    k.require(len(draws) == s["answers"], "Unexpected response count")
    summary = {
        f: s[f]
        for f in ("stage", "decision", "flags", "seal", "answers", "updates", "automatic_launch")
    }
    summary.update(
        source_summary_sha256=k.sha(work / "k3_summary.json"),
        fixed_first32=screening(screen[:32]),
        all_examined=screening(screen),
        enriched_panel=panel_stats(panel) if panel else dict(status="NOT_RUN"),
        hypothetical_groups=groups_stats(groups) if groups else dict(status="NOT_RUN"),
        hypothetical_mixed_D=s.get("hypothetical_mixed_D"),
        costs={
            block: costs(
                [r for r in receipts if r["block"] == block],
                [x for x in draws if x["block"] == block],
            )
            for block in BLOCKS
        },
        total=costs(receipts, draws),
        loads=[
            {f: row[f] for f in ("job", "hash_seconds", "load_seconds", "peak_GiB")}
            for row in map(load, sorted((work / "run").glob("load_*.json")))
        ],
        notes=[
            "Descriptive only. Fixed first 32 vs adaptive total. Panel is enriched.",
            "known >=6/8 includes strict8. remaining <6/8. Types are separate subsets.",
            "Q_ind and unprefixed behavior rates use within-item products per official scorer.",
            "Q_pair and paired_* align replicate 0/1 across sides within each item.",
            "Cell = variant then instruction. K/V are alias matches, not inferred sources.",
            "CB miss means no official K hit. Truncation stays a miss.",
            "slot and draws_line are 1-based. group_slot, draw and replicate are 0-based.",
            "Mixed = 1..7 wins among policy-kept groups. Masks are hypothetical. No training.",
            "Per-request generation and replay exclude load, queue and overhead. No wall estimate.",
            "Tokens include sampled EOS and exclude padding. Peaks are allocated GiB.",
        ],
    )
    out.mkdir(parents=True, exist_ok=False)
    k.write(out / "draws.jsonl", draws)
    table(out / "closed.csv", screen, list(screen[0]))
    table(out / "panel.csv", panel, ["slot", "id", "kind", "cb8", *METRICS])
    table(out / "groups.csv", groups, ["slot", "id", "group_slot", "cell", "wins", "focus", "ccf"])
    table(out / "receipts.csv", receipts, list(receipts[0]))
    table(
        out / "errors.csv", errors, ["block", "slot", "cell", "key", "draw", "reason", "draws_line"]
    )
    (out / "readout.json").write_text(k.dump(summary) + "\n", encoding="utf8")


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("v2", "work", "new_out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    export(tool(args.v2), args.work, args.new_out)
