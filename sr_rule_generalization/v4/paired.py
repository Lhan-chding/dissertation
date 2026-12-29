"""Local paired readout. Only the original audited scoring functions determine rewards."""

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

from sr_rule_generalization.v4 import cues, series_fix


def need(value, msg):
    if not value:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def load(path):
    return json.loads(path.read_text())


def table(path, data):
    with path.open("x", newline="") as stream:
        out = csv.DictWriter(stream, fieldnames=list(data[0]))
        out.writeheader()
        out.writerows(data)


def keyed(items, n):
    d = {(r["key"], r["draw"]): r for r in items}
    need(len(d) == len(items) == n, "missing or duplicate draw")
    return d


def gemma(v2, old, new, out, fixed=None):
    from audit import assess, per_answer

    source = v2 / "gemma_kit/locked/data/pilot.jsonl"
    need(sha(source) == "6a10612c74ed3ee7994b10ed0c7826ff23d85fcb632e2f25fe642fdc5222ac7c", "cases")
    meta = {r["key"]: r for r in rows(source) if r["task"] == "B"}
    prev = keyed(rows(old / "G3/L/pilot/records.jsonl"), 200)
    images = {
        x["key"]: x["image_sha256"] for x in csv.DictReader((old / "G3/L/review/draws.csv").open())
    }
    comparison = []
    conditions = [("L", old / "G3/L")]
    if new:
        conditions.append(("G4", new / "G4"))
    if fixed:
        need(new is not None, "G4 baseline required")
        conditions.append(("G4F", fixed / "G4F"))
    for name, folder in conditions:
        path = folder / "pilot/records.jsonl"
        receipt = load(folder / "done.json")
        need(
            receipt["records"] == sha(path) and receipt["audit"] == sha(folder / "audit.json"),
            "G hash",
        )
        data = keyed(rows(path), 200)
        need(data.keys() == prev.keys(), "unexpected G panel")
        targets = {}
        for (key, i), x in data.items():
            m = meta[key.replace(".ONLY.", ".DEV.")]
            p = prev[key, i]["r"]
            prompt = p["prompt"]
            if name != "L":
                prompt = (series_fix if name == "G4F" else cues).chart(prompt)
            targets[key] = dict(m, key=key, prompt=prompt, image_sha256=images[key])
            r = x["r"]
            need(
                r["prompt"] == prompt
                and p["draw_seed"] == r["draw_seed"]
                and p["group_seed"] == r["group_seed"]
                and p["sampling_parameters"] == r["sampling_parameters"]
                and p["policy_sha256"] == r["policy_sha256"] == r["reference_sha256"],
                "G pairing",
            )
            a = per_answer(x, m)
            op = m["private_case"]["task"]["query"]["aggregate"]
            role = m["authority"] + m.get("variant", "D")
            reason = x["s"].get("reason")
            comparison.append(
                dict(
                    stage=name,
                    key=key,
                    draw=i,
                    cell=role,
                    operation=op,
                    image=images[key],
                    source=x["s"]["source"],
                    reason=reason,
                    known=x["s"]["c_known"],
                    certificate_reason=x["s"].get("certificate_reason"),
                    S=x["s"]["S"],
                    B=x["s"]["B"],
                    A=x["s"]["A"],
                    group_seed=r["group_seed"],
                    draw_seed=r["draw_seed"],
                    **a,
                )
            )
        result = assess("L", list(targets.values()), list(data.values()))
        if name != "L":
            result.update(stage=name, layout="L", updates=0)
        need(json.loads(json.dumps(result)) == load(folder / "audit.json"), "G audit mismatch")
        print(name, result["signal"], result["G_total"])
    table(out / "chart_draws.csv", comparison)
    diffs = []
    for name, _ in conditions:
        block = {r["key"]: r for r in comparison if r["stage"] == name and ".M50." not in r["key"]}
        for k in sorted(block):
            if ".ONLY." not in k:
                continue
            d = k.replace(".ONLY.", ".DEV.")
            diffs.append(
                dict(
                    stage=name,
                    key=k,
                    image=block[k]["image"],
                    cells=block[k]["cells"],
                    **{
                        prefix + v: block[q][v]
                        for prefix, q in [("dev_", d), ("only_", k)]
                        for v in ["chart_exact", "c", "J_eval", "valid"]
                    },
                )
            )
    table(out / "only.csv", diffs)


def knowledge(v2, old, blind, new, out):
    from kpilot import get_tool

    k = get_tool(v2.parent)
    source = blind / "base/roots_private.jsonl"
    manifest = load(old / "K3/base/manifest.json")
    need(sha(source) == manifest["files"][source.name], "unsealed K3 inputs")
    facts = rows(source)[:32]
    positions = {r["id"]: i for i, r in enumerate(facts, 1)}
    cb = rows(old / "K3/closed_scores_private.jsonl")
    need([r["id"] for r in facts] == [r["id"] for r in cb], "closed order")
    facts = [dict(r, cb8=x["cb8"]) for x, r in zip(cb, facts, strict=True)]
    known = [r for r in facts if r["cb8"] >= 6]
    panel = (known + [r for r in facts if r["cb8"] < 6])[:16]
    need(len(known) == 6, "wrong closed pool")
    reqs, index = k.train(known[:4], "pilot")
    info = {r["key"]: r for r in index}
    byid = {r["id"]: r for r in facts}
    conditions = [("K3", old / "K3")]
    if new:
        conditions.append(("K4", new / "K4"))
    data = []
    counts = []
    paired = []
    for name, folder in conditions:
        result = load(folder / ("done.json" if name == "K4" else "k3_summary.json"))
        report = result if name == "K4" else result["enriched_panel"]
        masks = rows(folder / "hypothetical_masks.jsonl")
        labels = {}
        for part, qs, stage in [("pairs", k.pairs(panel), "pilotPair"), ("groups", reqs, "pilot")]:
            if name == "K4":
                qs = [dict(q, prompt=cues.knowledge(q["prompt"])) for q in qs]
            proof = load(folder / "run" / part / (stage + ".json"))
            file = folder / (part + ".jsonl")
            need(proof["requests"] == k.h(qs) and sha(file) == proof["responses"], "K batch")
            actual = k.checked(file, qs)
            for q in qs:
                key = q["key"]
                _, idx, v, side, _ = key.split(".")
                fact = byid[idx]
                for i in range(q["n"]):
                    r = actual[key, i]
                    need(q["rng"] == r["rng"] and k.h(q) == r["request_sha256"], "K signature")
                    match = "K" if k.one(r, fact["K"]) else "V" if k.one(r, fact["V"]) else "other"
                    hit = int(match == ("V" if v + side == "DD" else "K"))
                    data.append(
                        dict(
                            stage=name,
                            block=part,
                            slot=positions[idx],
                            id=idx,
                            cell=v + side,
                            key=key,
                            draw=i,
                            cb8=fact["cb8"],
                            match=match,
                            hit=hit,
                            truncated=r["truncated"],
                        )
                    )
                    labels[key, i] = match
                if part == "groups":
                    z = info[key]
                    matches = [labels[key, i] for i in range(8)]
                    hits = [k.one(actual[key, i], z["accepted"]) for i in range(8)]
                    for arm in ("focus", "ccf"):
                        m = next(
                            a
                            for a in masks
                            if a["arm"] == "pilot_mask_" + arm and a["slot"] == z["slot"]
                        )
                        need(hits == m["J"] == m["c"] and m["policy_keep"] == z[arm], "K mask")
                    counts.append(
                        dict(
                            stage=name,
                            slot=positions[idx],
                            cell=v + side,
                            win=sum(hits),
                            K=matches.count("K"),
                            V=matches.count("V"),
                            other=matches.count("other"),
                            both_values=int(v == "D" and {"K", "V"} <= set(matches)),
                            focus=z["focus"],
                            ccf=z["ccf"],
                        )
                    )
        for subset, items in [
            ("all", panel),
            ("known", known),
            ("strict8", [r for r in known if r["cb8"] == 8]),
            ("remaining", [r for r in panel if r["cb8"] < 6]),
        ]:
            pairs = Counter()
            products = 0
            for fact in items:
                choices = [
                    "".join(
                        labels[k.job(fact, "pilotPair", side, "D", j)["key"], 0] for side in "DK"
                    )
                    for j in range(2)
                ]
                pairs.update(choices)
                products += sum(x.startswith("V") for x in choices) * sum(
                    x.endswith("K") for x in choices
                )
            n = 2 * len(items)
            d = sum(y for x, y in pairs.items() if x.startswith("V"))
            h = sum(y for x, y in pairs.items() if x.endswith("K"))
            qi = products / (2 * n)
            if subset != "remaining":
                compare = report["metrics"][subset]
                need(
                    (d / n, h / n, qi) == (compare["pD"], compare["pK"], compare["Q_ind"]), "panel"
                )
            paired.append(
                dict(
                    stage=name,
                    subset=subset,
                    n=n,
                    doc=d,
                    knowledge=h,
                    both=pairs["VK"],
                    Q_pair=pairs["VK"] / n,
                    Q_ind=qi,
                    both_doc=pairs["VV"],
                    both_original=pairs["KK"],
                    reversed=pairs["KV"],
                    other=n - sum(pairs[c] for c in ("VV", "KK", "VK", "KV")),
                )
            )
    table(out / "knowledge_draws.csv", data)
    table(out / "knowledge_groups.csv", counts)
    table(out / "knowledge_pairs.csv", paired)


def main():
    ap = argparse.ArgumentParser()
    for key in ("v2", "v3", "out", "new"):
        ap.add_argument("--" + key, type=Path, required=key != "new")
    ap.add_argument("--fixed", type=Path, help="Gemma-only G4F evidence")
    a = ap.parse_args()
    sys.path[:0] = [str(a.v3 / "kit" / x) for x in ("g3", "k3")]
    a.out.mkdir(parents=True, exist_ok=False)
    gemma(a.v2 / "kit", a.v3 / "received", a.new, a.out, a.fixed)
    if a.fixed:
        return
    knowledge(a.v2 / "kit", a.v3 / "received", a.v3 / "blind", a.new, a.out)


if __name__ == "__main__":
    main()
