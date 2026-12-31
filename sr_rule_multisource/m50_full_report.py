"""Read sealed trajectories in place. Compare the same 32 roots after 4 and 24 updates."""

import argparse

from sr_rule_mechanism.runtime.training import load_json, object_sha, read_rows, require

from . import (
    dev96,
    m50_compare,
    m50_observe,
    m50_repeat_report,
    step4,
)
from . import (
    m50_full as full,
)
from . import (
    m50_panel as panel,
)
from . import (
    m50_repeat as repeats,
)
from . import (
    m50_report as report,
)
from . import (
    pilot_run as pilot,
)
from .m50_full_panel import ARMS, FIRST, LAST, OUT, REPS, setup


def check_score(row, arm):
    require(
        row["arm"] == arm
        and row["variant"] == "D3"
        and row["authority"] in report.ROLES
        and row["source"] in report.SOURCES
        and row["order"] in report.ORDERS,
        "Bad D3 record",
    )
    require(all(type(row[k]) is int and row[k] in (0, 1) for k in report.BITS), "Bad score bit")
    # Native reward checks the final answer and certificate, not the source binding.
    require(
        row["target"] == int(row["source"] == row["authority"])
        and row["target"] <= row["json_valid"]
        and row["J_train"] <= row["J_eval"] <= row["json_valid"],
        "Inconsistent score",
    )


def matched(scores, dev):
    roots = sorted({r["root_id"] for r in dev})
    require(len(roots) == 32 and len(dev) == 192, "Wrong DEV")
    counts, events = {}, {}
    inputs = {}
    seeds = {}
    for arm in report.ARMS:
        index = {}
        for r, s in zip(dev, scores[arm], strict=True):
            check_score(s, arm)
            key = tuple(r[k] for k in ("root_id", "order", "authority"))
            require(
                key not in index
                and all(s[k] == r[k] for k in ("root_id", "order", "authority", "key"))
                and s["draw"] == 0,
                "Unmatched evaluation",
            )
            require(
                inputs.setdefault(key, s["prompt_tensor_hash"]) == s["prompt_tensor_hash"]
                and seeds.setdefault((key[0], key[2]), s["seed"])
                == s["seed"]
                == str(pilot.seed_for(r)),
                "Changed input or seed",
            )
            index[key] = s
        counts[arm], events[arm] = {}, {}
        for o in report.ORDERS:
            groups = [{a: index[root, o, a] for a in report.ROLES} for root in roots]
            counts[arm][o] = {
                a: report._counts([g[a] for g in groups], "J_eval") for a in report.ROLES
            }
            events[arm][o] = [report._joint(g) for g in groups]
        events[arm]["both"] = [
            {k: x[k] * y[k] for k in x}
            for x, y in zip(events[arm]["RT"], events[arm]["TR"], strict=True)
        ]
        for o, rows in events[arm].items():
            joint = {k: sum(v[k] for v in rows) for k in rows[0]}
            if o == "both":
                counts[arm][o] = joint
            else:
                counts[arm][o]["joint"] = joint
    paired = {}
    for a, b in (("BI", "ONE"), ("BI", "M50"), ("ONE", "M50")):
        paired[a + "-" + b] = {
            o: {
                k: report._paired([v[k] for v in rows], [v[k] for v in events[b][o]])
                for k in rows[0]
            }
            for o, rows in events[a].items()
        }
    p = paired["BI-ONE"]["both"]["Q3"]
    primary = dict(
        **p,
        BI=counts["BI"]["both"]["Q3"],
        ONE=counts["ONE"]["both"]["Q3"],
        p_exact_descriptive=report._exact(p["gain"], p["loss"]),
    )
    return dict(n=len(roots), counts=counts, paired=paired, primary=primary)


def history(src, root, rows, arm):
    groups = []
    for n in range(1, LAST + 1):
        path = (src if n < FIRST else root) / f"step-{n:03d}"
        block = rows[16 * (n - 1) : 16 * n]
        vals = m50_compare.checked_step(
            arm, n, block, read_rows(path / "SCORES.jsonl"), read_rows(path / "TRACES.jsonl")
        )
        for s in vals:
            check_score(s, arm)
            require(s["kl_keep"] == 1 and s["mode"] == "on_policy", "Wrong KL or policy")
        for i in range(0, 128, 8):
            g = vals[i : i + 8]
            f = 8 * sum(s["target"] * s["J_train"] for s in g) - sum(s["target"] for s in g) * sum(
                s["J_train"] for s in g
            )
            require(all(s["F"] == f for s in g), "Changed group association")
            groups.append(g)
    return groups


def collect(rep, plan, train, dev):
    dest = OUT / f"r{rep}"
    before = repeats.OUT / f"r{rep}"
    pixels = {}
    step4.KIT = repeats.BASE
    _, _, baseline = m50_observe.analyze(
        load_json(repeats.BASE / "fork.json"), "M50", dev, pixels=pixels
    )
    require(baseline == read_rows(repeats.BASE / "observed/M50.jsonl"), "Changed frozen M50")
    by_arm = {"M50": baseline}
    traces = {}
    usage = {}
    for arm in ARMS:
        src, prior, ident = full.parent(rep, arm, plan)
        root = dest / arm
        last, previous = full.chain(root, ident, prior)
        ep = full.endpoint(root, ident)
        require(last["step"] == LAST and ep["previous"] == previous, "Incomplete chain")
        groups = history(src, root, train, arm)
        traces[arm] = groups
        usage[arm] = {
            str(i): report._window(groups[16 * (i - 1) : 16 * i]) for i in range(1, LAST + 1)
        }
        usage[arm]["all"] = report._window(groups)
        folder = dest / "eval"
        for i in range(4):
            require(load_json(folder / f"{arm}-{i}.json")["run"] == object_sha(ep), "Wrong shard")
        by_arm[arm] = []
        with repeats.scope(OUT, ident):
            step4.KIT = OUT
            for i, row in enumerate(dev):
                raw, rec = pilot.trajectory(folder, arm, i, row, ep)
                panel.validate_raw(row, raw, ep["policies"][arm], ep["reference"])
                require(
                    pixels[row["root_id"]] == raw[0]["input_routing"]["processed_pixel_sha256"],
                    "Different image",
                )
                (s,) = step4.score_batch(row, raw, arm, rec, ident["code"])
                by_arm[arm].append(m50_observe.observation(s))
    for one, bi in zip(traces["ONE"], traces["BI"], strict=True):
        require(
            all(
                x[k] == y[k]
                for x, y in zip(one, bi, strict=True)
                for k in ("key", "draw", "group_seed", "prompt_tensor_hash", "reference_sha256")
            ),
            "Unpaired training",
        )
    metrics = matched(by_arm, dev)
    original = load_json(before / "results.json")
    metrics["step4"] = original["primary"]
    metrics["off_target_J"] = {
        a: sum(s["J_train"] and not s["target"] for g in traces[a] for s in g) for a in ARMS
    }
    metrics["off_target_eval"] = {
        a: sum(s["J_eval"] and not s["target"] for s in by_arm[a]) for a in ARMS
    }
    dev96.stable(dest / "scores.jsonl", [s for a in report.ARMS for s in by_arm[a]], True)
    dev96.stable(dest / "training.json", usage)
    dev96.stable(dest / "results.json", metrics)
    print(rep, metrics["primary"])


def finish():
    metrics = {r: load_json(OUT / f"r{r}/results.json") for r in REPS}
    result = m50_repeat_report.summary(metrics)
    result["step4_deltas_pp"] = [metrics[r]["step4"]["delta_pp"] for r in REPS]
    text = m50_repeat_report.render(metrics, result).replace(
        "三组训练采样重复", "三组训练采样重复 · 第 24 步"
    )
    text += (
        "\n第 4 步的三组差值依次为 "
        + "、".join(f"{v:+.3f}" for v in result["step4_deltas_pp"])
        + " 个百分点。原始 25 个百分点来自此前单独的四步实验。\n"
    )
    path = OUT / "SUMMARY_zh.md"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)
    dev96.stable(OUT / "summary.json", result)
    print(result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", type=int, choices=REPS)
    arg = ap.parse_args()
    if arg.rep is None:
        finish()
    else:
        _, plan, rows, dev = setup()
        collect(arg.rep, plan, rows[arg.rep], dev)
