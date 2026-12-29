"""Read-only postflight of a completed G3 stage. No sampling, optimization or image export."""

import argparse
import csv
import hashlib
import json
import math
import os
import sys
from pathlib import Path


def table(path, items):
    if items:
        with path.open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=items[0])
            writer.writeheader()
            writer.writerows(items)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def review(stage, dest):
    from audit import per_answer
    from plan import N, dump, load, need, read, save, verify
    from verify import check

    from sr_rule_gemma_pilot import oracle
    from sr_rule_gemma_pilot.preflight import digest

    work = Path(os.environ["G3_WORK"])
    root = work / stage
    check(work, stage)
    lock, targets = verify(root)
    pilot = root / "pilot"
    endpoint = load(pilot / "frozen.json")
    identity = endpoint["identity"]
    protocol = load(pilot / "protocol.json")
    marker = load(root / "done.json")
    pre = load(root / "logs/preflight.json")
    need(
        endpoint["lock"] == lock
        and digest(protocol) == identity["protocol_sha256"]
        and protocol["code"]["kit"] == lock["kit"] == pre["kit"]
        and protocol["seed"] == 2026120711
        and load(pilot / "regression.json")["passed"] == 182,
        "Stage identity changed",
    )
    raw = read(pilot / "records.jsonl")
    items = {(x["key"], x["draw"]): x for x in raw}
    need(len(items) == len(raw) == N[stage], "Draw count")
    reqs, draws, assets, paired = [], [], [], []
    reports = {}
    for t in targets:
        key = t["key"]
        cell = t["authority"] + t.get("variant", "D")
        n = 8 if t["block"] == "TRAIN" else 1
        block = "G" if n == 8 else ("ONLY" if ".ONLY." in key else "DEV")
        part = load(pilot / "parts" / (key + ".json"))
        trace = pilot / "traces" / (key + ".pt")
        receipt = load(trace.with_suffix(".json"))
        need(
            receipt["visual_calls"] > 0
            and receipt["processors"] == []
            and sha(trace) == receipt["sha256"]
            and trace.stat().st_size == receipt["size"]
            and part["identity"] == identity
            and len(part["items"]) == n,
            "Trace mismatch " + key,
        )
        assets.append(dict(path=str(trace), size=receipt["size"], sha256=receipt["sha256"]))
        tokens = 0
        for i in range(n):
            row = items[key, i]
            r = row["r"]
            s = row["s"]
            cfg = r["sampling_parameters"]
            need(
                row == part["items"][i]
                and dump(s) == dump(oracle.score(t, r, i))
                and r["protocol_sha256"] == identity["protocol_sha256"]
                and r["policy_sha256"] == r["reference_sha256"] == protocol["adapter"]
                and r["image_routing"]["prefix_once"]
                and r["image_routing"]["image_token_count"] > 0
                and r["full_text"] == "{" + r["generated_text"]
                and r["prompt_tensor_hash"] == pre["inputs"][key]["input_tensor_hash"]
                and r["completion_token_count"] == len(r["tokens"]) == len(r["sampler_logprobs"])
                and all(map(math.isfinite, r["sampler_logprobs"]))
                and cfg["do_sample"]
                and cfg["max_new_tokens"] == 1536
                and cfg["temperature"] == cfg["top_p"] == cfg["repetition_penalty"] == 1
                and cfg["top_k"] == 0,
                f"Input, token or score mismatch {key}/{i}",
            )
            tokens += r["completion_token_count"]
            info = per_answer(row, t)
            draws.append(
                dict(
                    stage=stage,
                    block=block,
                    key=key,
                    draw=i,
                    cell=cell,
                    root=t["root_id"],
                    image_sha256=t["image_sha256"],
                    source=s["source"],
                    reason=s.get("reason"),
                    c_known=s["c_known"],
                    tokens=len(r["tokens"]),
                    **info,
                )
            )
            if block == "DEV" and cell == "CD":
                reports[t["root_id"]] = (key, r["draw_seed"], t["image_sha256"], info)
            if block == "ONLY":
                dev, seed, image, previous = reports[t["root_id"]]
                need(
                    r["draw_seed"] == seed
                    and t["image_sha256"] == image
                    and "REPORT BETA:" not in t["prompt"],
                    "Unpaired ONLY",
                )
                vals = {
                    f"{label}_{j}": v[j]
                    for label, v in (("dev", previous), ("only", info))
                    for j in (
                        "valid",
                        "chart_exact",
                        "ev_chart_all",
                        "c",
                        "SBA",
                        "J_eval",
                        "op_ok",
                        "series_ok",
                    )
                }
                paired.append(
                    dict(
                        stage=stage,
                        dev=dev,
                        only=key,
                        root=t["root_id"],
                        image_sha256=image,
                        seed=seed,
                        cells=info["cells"],
                        **vals,
                    )
                )
        reqs.append(
            dict(
                stage=stage,
                block=block,
                key=key,
                cell=cell,
                n=n,
                tokens=tokens,
                wrapper_seconds=part["seconds"],
                generate_seconds=receipt["generate_seconds"],
                peak_GiB=receipt["peak_GiB"],
                reserved_GiB=receipt["reserved_GiB"],
            )
        )
    need(len(paired) == (0 if stage == "R2" else 8), "ONLY count")
    need(marker["U"] == (pilot / "ADAM_B.json").exists(), "Adam marker")
    if marker["U"]:
        u = pilot / "U_B"
        commit = load(u / "COMMIT.json")
        state = load(u / "UPDATE.json")
        need(
            all(sha(u / k) == h for k, h in commit["files"].items())
            and state["g0_unchanged"]
            and state["frozen_base_unchanged"]
            and state["optimizer_calls"] == state["scheduler_calls"] == 1
            and state["policy_before_sha256"] == state["reference_sha256"] == protocol["adapter"]
            and state["policy_sha256"] != protocol["adapter"]
            and state["reload_logits_max_abs"] == 0
            and state["parameter_update_norm"] > 0,
            "U evidence",
        )
        assets.append(
            dict(
                path=str(u / "state.pt"),
                size=(u / "state.pt").stat().st_size,
                sha256=commit["files"]["state.pt"],
            )
        )
    assets.append(
        dict(
            path=str(pilot / "g0.pt"),
            size=(pilot / "g0.pt").stat().st_size,
            sha256=sha(pilot / "g0.pt"),
        )
    )
    dest.mkdir()
    table(dest / "requests.csv", reqs)
    table(dest / "draws.csv", draws)
    table(dest / "only.csv", paired)
    table(dest / "assets.csv", assets)
    result = dict(
        stage=stage,
        requests=len(reqs),
        rescored=len(draws),
        tokens=sum(r["tokens"] for r in reqs),
        generate_seconds=sum(r["generate_seconds"] for r in reqs),
        wrapper_seconds=sum(r["wrapper_seconds"] for r in reqs),
        sampling_peak_GiB=max(r["peak_GiB"] for r in reqs),
        U=marker["U"],
        decision=marker["decision"],
        records=marker["records"],
    )
    save(dest / "verified.json", result)
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("R2", "P", "L"))
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    sys.path.insert(0, str(Path(os.environ["CODE3"]) / "g3"))
    review(args.stage, args.dest)
