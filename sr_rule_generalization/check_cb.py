"""Independently verify the early-stop K panel and export draw-level strict scores."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def check(out, dest, k):
    run, panel = out / "k_run", out / "k_r1"
    data = out / "k_cb.jsonl"
    funnel, protocol, receipt = (
        load(p) for p in (out / "k_funnel.json", run / "protocol.json", run / "pilotCB.json")
    )
    jobs = list(k.read(panel / "pilot_cb.jsonl"))
    manifest = load(panel / "manifest.json")
    k.require(
        k.sha(panel / "manifest.json") == protocol["base_manifest"] == funnel["base"]
        and manifest["code"] == k.sha(Path(k.__file__)) == protocol["tool"]
        and k.sha(panel / "pilot_cb.jsonl") == manifest["files"]["pilot_cb.jsonl"]
        and k.sha(data) == receipt["responses"] == funnel["responses"]
        and k.h(jobs) == receipt["requests"]
        and k.h(protocol) == receipt["protocol"]
        and protocol["optimizer_steps"] == funnel["updates"] == 0
        and len(jobs) == len(funnel["cb8"]) == 16
        and funnel["stop"],
        "Panel identity or stop condition",
    )
    rows = k.checked(data, jobs)
    private = panel / "pilot_private.jsonl"
    k.require(k.sha(private) == manifest["files"][private.name], "Changed pilot")
    labels = list(k.read(private))
    details, metrics, diffs = [], [], []
    eos = set(protocol["config"]["eos_token_id"])
    for slot, (job, label) in enumerate(zip(jobs, labels, strict=True), 1):
        key = job["key"]
        k.require(job == k.job(label, "pilotCB", n=8), "Question or RNG changed")
        t, r = (run / s / (key + ".json") for s in ["traces", "replay"])
        trace, proof = load(t), load(r)
        payload, fingerprint = trace["payload"], trace["fingerprint"]
        k.require(
            trace["sha256"] == k.h(payload)
            and k.sha(t) == proof["trace_sha256"]
            and fingerprint["protocol_sha256"] == receipt["protocol"]
            and fingerprint["request_sha256"] == k.h(job)
            and not payload["processors"]
            and payload["raw_scores_equal"]
            and len(payload["rows"]) == 8,
            key,
        )
        scores, lp = [], []
        for draw, orig in enumerate(payload["rows"]):
            x = rows[key, draw]
            ids = x["tokens"]
            k.require(
                all(x[a] == v for a, v in orig.items())
                and x["rng"] == job["rng"]
                and x["replay_sha256"] == k.sha(r)
                and x["trace_sha256"] == k.sha(t)
                and x["request_sha256"] == k.h(job)
                and x["protocol_sha256"] == receipt["protocol"]
                and 1 <= len(ids) == x["completion_token_count"] == len(x["sampler_logprobs"]) <= 32
                and not eos.intersection(ids[:-1])
                and x["truncated"] == (ids[-1] not in eos) == (x["finish_reason"] == "length")
                and (not x["truncated"] or len(ids) == 32),
                f"{key}/{draw}",
            )
            scores.append(k.one(x, label["K"]))
            lp.extend(x["sampler_logprobs"])
            details.append(
                dict(
                    slot=slot,
                    key=key,
                    draw=draw,
                    rng=x["rng"],
                    raw=x["text"],
                    normalized=k.norm(x["text"]),
                    accepted=label["K"][0],
                    J=scores[-1],
                    c=scores[-1],
                    tokens=len(ids),
                    finish=x["finish_reason"],
                )
            )
        d = [abs(u - v) for u, v in zip(lp, proof["teacher_logprobs"], strict=True)]
        k.require(
            all(map(math.isfinite, d))
            and max(d) <= 5
            and sum(d) / len(d) <= 0.01
            and math.isclose(max(d), proof["stats"]["max_abs"], abs_tol=1e-7)
            and sum(scores) == funnel["cb8"][label["id"]],
            key,
        )
        diffs.extend(d)
        metrics.append(
            dict(
                slot=slot,
                key=key,
                question=label["q"],
                J_c=json.dumps(scores),
                cb8=sum(scores),
                generate=payload["generate_seconds"],
                replay=proof["replay_seconds"],
                peak_GiB=max(payload["peak_GiB"], proof["peak_GiB"]),
            )
        )
    known = sum(x["cb8"] >= 6 for x in metrics)
    k.require(
        known == funnel["known"] < 4
        and len(diffs) == receipt["tokens"]
        and len(details) == receipt["count"] == 128,
        "Inconsistent totals",
    )
    result = dict(
        reason="HOLD_INSUFFICIENT_ROOTS",
        known=known,
        strict=sum(x["cb8"] == 8 for x in metrics),
        correct=sum(x["J"] for x in details),
        blank=sum(not x["normalized"] for x in details),
        n=len(details),
        truncated=sum(x["finish"] == "length" for x in details),
        tokens=len(diffs),
        mean_abs=sum(diffs) / len(diffs),
        max_abs=max(diffs),
        generate=sum(x["generate"] for x in metrics),
        replay=sum(x["replay"] for x in metrics),
        peak_GiB=max(x["peak_GiB"] for x in metrics),
        updates=0,
    )
    dest.mkdir()
    for name, values in [("roots", metrics), ("draws", details)]:
        with (dest / f"{name}.csv").open("x", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
    (dest / "verification.json").write_text(k.dump(result) + "\n")
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["kit", "out", "dest"]:
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.kit / "k_v2"))
    import knowledge

    check(args.out, args.dest, knowledge)
