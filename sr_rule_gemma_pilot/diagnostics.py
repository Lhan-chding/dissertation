"""Supplement the frozen pilot audit with paired and field-level diagnostics.

Run after tools/run_pilot.py, with the same verified KIT and its AUDIT_DIR.
All labels and rewards come from the native scorer. This module never samples.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def fraction(n, d):
    return n / d if d else None


def by(rows, field):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[field]].append(row)
    return grouped


def alternate_evidence(case, text, valid):
    """Count queried B categories cited under the other label, even on agreement trials."""
    if case["task"] != "B" or not valid:
        return None
    try:
        entries = json.loads(text)["evidence"]
    except (KeyError, TypeError, ValueError, RecursionError):
        return None
    if not isinstance(entries, list):
        return None
    other = "ReportBeta" if case["authority"] == "C" else "Beta"
    names = case["private_case"]["task"]["query"]["selected_categories"]
    return len(
        {
            x["category"]
            for x in entries
            if isinstance(x, dict) and x.get("series") == other and x.get("category") in names
        }
    )


def observations(checked, raw, meta):
    """Retain unknown measurements. A failure can have multiple co-occurring causes."""
    scores = {(r["key"], r["draw"]): r for r in raw}
    details, cells = [], []
    for row in sorted(checked, key=lambda r: (r["key"], r["draw"])):
        key = row["key"]
        record = scores[key, row["draw"]]
        s = record["s"]
        base = dict(
            task=row["task"],
            block="DEV" if row["phase"].startswith("D") else row["phase"],
            phase=row["phase"],
            key=key,
            draw=row["draw"],
            root=row["root"],
            stratum=row["stratum"],
            authority=row["authority"],
            variant=row["variant"],
        )
        details.append(
            dict(
                **base,
                source=s["source"],
                finish=record["r"]["finish_reason"],
                tokens=row["n_tokens"],
                truncated=row["truncated"],
                valid=row["valid"],
                target=row["target"],
                c_known=int(s["c_known"]),
                sba=row["sba"],
                S=s["S"],
                B=s["B"],
                A=s["A"],
                schema=s.get("V"),
                cert_truth=s.get("certificate_truth"),
                cert_sufficient=s["certificate_sufficient"],
                denominator=s["answer_denominator"],
                alternate_cells=alternate_evidence(
                    meta[key], record["r"]["full_text"], row["valid"]
                ),
                J=row["J"],
                J_train=s["J_train"],
                J_eval=s["J_eval"],
                wrong_source=int(s["source"] in ("C", "X") and s["source"] != row["authority"]),
                target_without_reward=int(row["target"] and not row["J"]),
                reward_without_target=int(row["J"] and not row["target"]),
                strict_without_reward=int(row["sba"] and not row["J"]),
                answer_error_given_SB=int(s["S"] == s["B"] == 1 and s["A"] == 0),
            )
        )
        series = (
            "Alpha" if row["task"] == "A" else ("Beta" if row["authority"] == "C" else "ReportBeta")
        )
        if s["evidence_units"][series]["required"] != row["cell_total"]:
            raise ValueError(f"Evidence denominator mismatch at {key}")
        for name, ev in s["evidence_units"].items():
            missing, wrong, invalid = (len(ev[k]) for k in ("missing", "wrong", "invalid"))
            if (
                not ev["required"]
                == ev["reported"] + missing
                == ev["correct"] + wrong + invalid + missing
            ):
                raise ValueError(f"Evidence accounting mismatch at {key}")
            cells.append(
                dict(
                    **base,
                    series=name,
                    parseable=int(s["evidence_parseable"]),
                    required=ev["required"],
                    reported=ev["reported"],
                    correct=ev["correct"],
                    missing=missing,
                    wrong=wrong,
                    invalid=invalid,
                )
            )
    return details, cells


def evidence_counts(rows):
    out = {}
    for name, block in by(rows, "series").items():
        counts = {
            k: sum(r[k] for r in block)
            for k in ("required", "reported", "correct", "missing", "wrong", "invalid")
        }
        out[name] = dict(
            **counts,
            unreadable_draws=sum(1 - r["parseable"] for r in block),
            missing_on_parseable=sum(r["missing"] for r in block if r["parseable"]),
            recall=fraction(counts["correct"], counts["required"]),
            wrong_among_numeric=fraction(counts["wrong"], counts["correct"] + counts["wrong"]),
        )
    return out


def breakdown(rows, cells):
    counts = {
        k: sum(r[k] for r in rows)
        for k in (
            "valid",
            "truncated",
            "target",
            "sba",
            "J",
            "wrong_source",
            "target_without_reward",
            "reward_without_target",
            "strict_without_reward",
            "answer_error_given_SB",
        )
    }
    for field in ("S", "B", "A", "schema", "cert_truth", "cert_sufficient"):
        counts[field + "_fail"] = sum(r[field] == 0 for r in rows)
        counts[field + "_unknown"] = sum(r[field] is None for r in rows)
    if rows[0]["task"] == "B":
        counts["alternate_cited"] = sum(bool(r["alternate_cells"]) for r in rows)
        counts["strict_unrewarded_alternate"] = sum(
            bool(r["alternate_cells"]) and r["strict_without_reward"] for r in rows
        )
        thirds = [r for r in rows if r["denominator"] == 3]
        counts["thirds"] = dict(
            n=len(thirds),
            answer_correct=sum(r["A"] == 1 for r in thirds),
            sba=sum(r["sba"] for r in thirds),
            J=sum(r["J"] for r in thirds),
        )
    return dict(
        n=len(rows),
        **counts,
        source=Counter(r["source"] for r in rows),
        finish=Counter(r["finish"] for r in rows),
        evidence=evidence_counts(cells),
    )


def dev_pairs(rows):
    for root, pair in by(rows, "root").items():
        if len(pair) != 2:
            continue
        c, x = sorted(pair, key=lambda r: r["authority"])
        if [c["authority"], x["authority"]] != ["C", "X"]:
            raise ValueError(f"Unpaired DEV root {root}")
        pattern = {
            ("C", "X"): "both_correct",
            ("X", "C"): "reversed",
            ("C", "C"): "fixed_C",
            ("X", "X"): "fixed_X",
        }.get((c["source"], x["source"]), "other")
        yield dict(
            task=c["task"],
            root=root,
            stratum=c["stratum"],
            C_key=c["key"],
            X_key=x["key"],
            C_source=c["source"],
            X_source=x["source"],
            pattern=pattern,
            both_target=c["target"] * x["target"],
            both_sba=c["sba"] * x["sba"],
            both_J_eval=c["J_eval"] * x["J_eval"],
        )


def group_row(rows, case):
    """Only called on complete groups. P advantages are descriptive and never used."""
    rows = sorted(rows, key=lambda r: r["draw"])
    if [r["draw"] for r in rows] != list(range(8)):
        raise ValueError("A G8 group must contain exactly draws 0 to 7")
    rewards = [r["J_train"] for r in rows]
    hits = [r["target"] for r in rows]
    n, h = sum(rewards), sum(hits)
    mixed = 0 < n < 8
    sd = ((n / 8) * (1 - n / 8)) ** 0.5
    advantage = [(v - n / 8) / sd if mixed else 0.0 for v in rewards]
    assoc = 8 * sum(j * hits[i] for i, j in enumerate(rewards)) - n * h
    result = dict(
        task=case["task"],
        key=case["key"],
        slot=case["slot"],
        root=case["root_id"],
        cell=case["authority"] + case["variant"],
        J_train=json.dumps(rewards),
        target=json.dumps(hits),
        A_raw=json.dumps(advantage),
        rewarded=n,
        hits=h,
        kind="mixed" if mixed else ("perfect" if n else "zero"),
        association=assoc,
        sign="positive" if assoc > 0 else ("negative" if assoc < 0 else "zero"),
        mixed_all_target=int(mixed and h == 8),
        mixed_all_sba=int(mixed and all(r["sba"] for r in rows)),
    )
    for field in (
        "valid",
        "truncated",
        "sba",
        "answer_error_given_SB",
        "strict_without_reward",
        "target_without_reward",
        "reward_without_target",
    ):
        result[field] = sum(r[field] for r in rows)
    return result


def placebo_pairs(groups, meta):
    index = {g["key"]: g for g in groups}
    for p in groups:
        if p["cell"] != "XP":
            continue
        d = index.get(f"A.M50.01.{p['slot']:02}")
        if d is None:
            continue
        c1, c2 = meta[d["key"]], meta[p["key"]]
        metrics = c1["private_case"]["orders"]["shared_metrics"]
        if (
            d["cell"] != "XD"
            or metrics != c2["private_case"]["orders"]["shared_metrics"]
            or any(c1[k] != c2[k] for k in ("root_id", "group_seed", "image_sha256", "slot"))
        ):
            raise ValueError(f"Unmatched P control {p['key']}")
        row = dict(slot=p["slot"], root=p["root"], D=d["key"], P=p["key"], **metrics)
        for k in (
            "rewarded",
            "hits",
            "sba",
            "valid",
            "truncated",
            "association",
            "strict_without_reward",
        ):
            row.update({f"D_{k}": d[k], f"P_{k}": p[k], f"P_minus_D_{k}": p[k] - d[k]})
        yield row


def review_flags(result, screen):
    """Show every applicable trigger, including those hidden by decision precedence."""
    issues = []
    blocks = result["blocks"]
    if result["missing_draws"]:
        issues.append("INCOMPLETE")
    if result["technical_issues"]:
        issues.append("TECH_REVIEW")
    d0 = blocks.get("D0", {})
    if d0.get("n") == 16 and d0["all"]["valid"] * 16 < screen["D0_min_valid_out_of_16"]:
        issues.append("D0_FORMAT_REVIEW")
    for phase, n in (("DEV", 64), ("G", 128), ("P", 48)):
        b = blocks.get(phase, {})
        if b.get("n") != n:
            continue
        if (
            b["all"]["valid"] < screen["min_json_fraction"]
            or b["all"]["truncated"] > screen["max_truncation_fraction"]
        ):
            issues.append(f"{phase}_FORMAT_REVIEW")
        if phase == "G":
            signal = b["signal"]
            if signal["all"]["mixed"] < screen["min_mixed_M50"]:
                issues.append("G_FEW_MIXED")
            for side in ("CD", "XD"):
                if signal[side]["mixed"] < screen["min_mixed_per_D_side"]:
                    issues.append(f"G_{side}_NO_MIXED")
            if sum(signal[k]["positive"] for k in ("CD", "XD")) < screen["min_positive_D_total"]:
                issues.append("G_D_NO_POSITIVE")
        if phase == "P" and not b["signal"]["XP"]["mixed"]:
            issues.append("P_NO_MIXED")
    return issues


def summarize(rows, cells, pairs, groups, report, screen):
    out = {}
    for task, result in report["tasks"].items():
        sub = [r for r in rows if r["task"] == task]
        p = [r for r in pairs if r["task"] == task]
        summary = dict(
            decision=result["decision"],
            triggers=review_flags(result, screen),
            dev_pairs=len(p),
            patterns=Counter(r["pattern"] for r in p),
            both_strict=sum(r["both_sba"] for r in p),
            both_rewarded=sum(r["both_J_eval"] for r in p),
            breakdown={},
            groups={},
        )
        for block, data in by(sub, "block").items():
            for side, selected in by(data, "authority").items():
                keys = {r["key"] for r in selected}
                summary["breakdown"][f"{block}_{side}"] = breakdown(
                    selected, [r for r in cells if r["key"] in keys]
                )
        for name, values in by([g for g in groups if g["task"] == task], "cell").items():
            mixed = [g for g in values if g["kind"] == "mixed"]
            keys = {g["key"] for g in values}
            summary["groups"][name] = dict(
                groups=len(values),
                kinds=Counter(g["kind"] for g in values),
                mixed_association=Counter(g["sign"] for g in mixed),
                mixed_all_target=sum(g["mixed_all_target"] for g in mixed),
                mixed_all_sba=sum(g["mixed_all_sba"] for g in mixed),
                draws=breakdown(
                    [r for r in sub if r["key"] in keys], [r for r in cells if r["key"] in keys]
                ),
            )
        out[task] = summary
    return out


def examples(rows, raw, meta):
    """Fixed first two DEV answers per side plus the first occurrence of each issue."""
    lookup = {(x["key"], x["draw"]): x for x in raw}
    for task, block in by(rows, "task").items():
        chosen = defaultdict(list)
        for side in ("C", "X"):
            dev = [r for r in block if r["block"] == "DEV" and r["authority"] == side]
            for row in dev[:2]:
                chosen[row["key"], row["draw"]].append(f"DEV_{side}")
        for field, value in (
            ("J", 1),
            ("J", 0),
            ("valid", 0),
            ("truncated", 1),
            ("wrong_source", 1),
            ("target_without_reward", 1),
            ("reward_without_target", 1),
            ("strict_without_reward", 1),
            ("c_known", 0),
            ("answer_error_given_SB", 1),
        ):
            row = next((r for r in block if r[field] == value), None)
            if row:
                chosen[row["key"], row["draw"]].append(f"{field}={value}")
        for (key, draw), reasons in chosen.items():
            d = meta[key]
            yield dict(
                task=task,
                reasons=reasons,
                authority=d["authority"],
                image_sha256=d["image_sha256"],
                prompt=d["prompt"],
                private_case=d["private_case"],
                record=lookup[key, draw],
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kit", type=Path)
    parser.add_argument("audit", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.kit.resolve() / "tools"))
    import locked
    import pilot

    tech = json.loads((args.audit / "tech.json").read_text())
    raw = list(locked.read(args.audit / "records.jsonl"))
    screen = json.loads((args.kit / "config/plan.json").read_text())["screen"]
    if tech["pilot_sha256"] != locked.sha(locked.DATA / "pilot.jsonl"):
        raise ValueError("Pilot manifest changed")
    report, checked = pilot.summarize(raw, locked.MODEL, tech["g0_sha256"], tech)
    saved = json.loads((args.audit / "review/pilot_summary.json").read_text())
    if saved != report:
        raise ValueError("Supplement disagrees with the primary pilot audit")
    meta = {d["key"]: d for d in locked.read(locked.DATA / "pilot.jsonl")}
    rows, cells = observations(checked, raw, meta)
    pairs = list(dev_pairs([r for r in rows if r["block"] == "DEV"]))
    groups = [group_row(g, meta[k]) for k, g in by(rows, "key").items() if len(g) == 8]
    matched = list(placebo_pairs(groups, meta))
    summary = summarize(rows, cells, pairs, groups, report, screen)
    dest = args.audit / "extra"
    dest.mkdir()
    locked.dump(dest / "summary.json", summary)
    locked.emit(dest / "examples.jsonl", examples(rows, raw, meta))
    for name, records in (
        ("dev_pairs", pairs),
        ("groups", groups),
        ("paired_p", matched),
        ("errors_by_draw", rows),
        ("evidence", cells),
    ):
        if records:
            with (dest / (name + ".csv")).open("x", newline="", encoding="utf8") as f:
                writer = csv.DictWriter(f, fieldnames=records[0])
                writer.writeheader()
                writer.writerows(records)


if __name__ == "__main__":
    main()
