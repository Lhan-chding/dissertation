"""Frozen M50 test comparison. Each paired observation is one six-condition root."""

# ruff: noqa: RUF001

from statistics import mean, median, stdev

from sr_rule_mechanism.runtime.training import require

from . import m50_full_report as full
from . import m50_report as report
from . import pilot_run as pilot

N = 256
REPS = ("1", "2", "3")
LABELS = ("M50", *(f"r{i}-{a}" for i in REPS for a in ("ONE", "BI")))


def _events(scores, rows, roots, arm, prompts, seeds):
    index = {}
    for r, s in zip(rows, scores, strict=True):
        full.check_score(s, arm)
        key = (r["root_id"], r["order"], r["authority"])
        require(
            key not in index
            and all(s[k] == r[k] for k in ("root_id", "authority", "order", "key", "variant"))
            and s["draw"] == 0,
            "Unmatched evaluation",
        )
        require(
            s["prompt_tensor_hash"]
            and prompts.setdefault(key, s["prompt_tensor_hash"]) == s["prompt_tensor_hash"]
            and seeds.setdefault((key[0], key[2]), s["seed"])
            == s["seed"]
            == str(pilot.seed_for(r)),
            "Changed input or seed",
        )
        index[key] = s
    counts, events = {}, {}
    for order in report.ORDERS:
        groups = [{a: index[root, order, a] for a in report.ROLES} for root in roots]
        counts[order] = {a: report._counts([g[a] for g in groups], "J_eval") for a in report.ROLES}
        events[order] = [report._joint(g) for g in groups]
    events["both"] = [
        {k: x[k] * y[k] for k in x} for x, y in zip(events["RT"], events["TR"], strict=True)
    ]
    for order, block in events.items():
        totals = {k: sum(v[k] for v in block) for k in block[0]}
        if order == "both":
            counts[order] = totals
        else:
            counts[order]["joint"] = totals
    return counts, events


def _compare(i, counts, events, off_target):
    label = {a: "M50" if a == "M50" else f"r{i}-{a}" for a in report.ARMS}
    paired = {}
    for a, b in (("BI", "ONE"), ("BI", "M50"), ("ONE", "M50")):
        paired[a + "-" + b] = {
            o: {
                k: report._paired([v[k] for v in block], [v[k] for v in events[label[b]][o]])
                for k in block[0]
            }
            for o, block in events[label[a]].items()
        }
    p = paired["BI-ONE"]["both"]["Q3"]
    primary = dict(
        **p,
        BI=counts[label["BI"]]["both"]["Q3"],
        ONE=counts[label["ONE"]]["both"]["Q3"],
        p_exact_descriptive=report._exact(p["gain"], p["loss"]),
    )
    return dict(
        n=N,
        counts={a: counts[tag] for a, tag in label.items()},
        paired=paired,
        primary=primary,
        off_target_eval={a: off_target[tag] for a, tag in label.items()},
    )


def _summary(metrics, n):
    deltas = []
    for i in REPS:
        m = metrics[i]
        p = m["primary"]
        require(
            m["n"] == n
            and sum(p[k] for k in ("gain", "loss", "neither", "both")) == n
            and p["BI"] == m["counts"]["BI"]["both"]["Q3"] == p["gain"] + p["both"]
            and p["ONE"] == m["counts"]["ONE"]["both"]["Q3"] == p["loss"] + p["both"]
            and p["delta_pp"] == 100 * (p["gain"] - p["loss"]) / n,
            "Inconsistent paired counts",
        )
        deltas.append(p["delta_pp"])
    return dict(
        deltas_pp=deltas,
        mean_pp=mean(deltas),
        median_pp=median(deltas),
        sample_sd_pp=stdev(deltas),
        positive=sum(x > 0 for x in deltas),
        at_least_25=sum(x >= 25 for x in deltas),
    )


def summarize(scores, rows, dev_results):
    require(set(scores) == set(LABELS) and set(dev_results) == set(REPS), "Missing model or DEV")
    roots = sorted({r["root_id"] for r in rows})
    require(
        len(roots) == N and len(rows) == len({r["key"] for r in rows}) == N * 6,
        "Incomplete test",
    )
    prompts, seeds, counts, events, off_target = {}, {}, {}, {}, {}
    require(all(len(v) == len(rows) for v in scores.values()), "Incomplete draws")
    reference = scores["M50"][0]["reference_sha256"]
    for tag in LABELS:
        values = scores[tag]
        require(
            reference
            and values[0]["policy_sha256"]
            and all(
                s["policy_sha256"] == values[0]["policy_sha256"]
                and s["reference_sha256"] == reference
                for s in values
            ),
            "Missing draw or changed policy",
        )
        counts[tag], events[tag] = _events(values, rows, roots, tag.split("-")[-1], prompts, seeds)
        off_target[tag] = sum(s["J_eval"] and not s["target"] for s in values)
    test = {i: _compare(i, counts, events, off_target) for i in REPS}
    return dict(
        test=test,
        summary=_summary(test, N),
        dev=dev_results,
        dev_summary=_summary(dev_results, 32),
    )


def _table(metrics, summary, n):
    lines = [
        f"每组 {n} 道底题。新增与丢失按同题 BI 相对 ONE 计算，差值单位为百分点。",
        "",
        "|组别|M50 Q3|ONE Q3|BI Q3|新增|丢失|差值|M50 J|ONE J|BI J|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i in REPS:
        m = metrics[i]
        p = m["primary"]
        base, one, bi = (m["counts"][a]["both"] for a in report.ARMS)
        lines.append(
            f"|r{i}|{base['Q3']}|{one['Q3']}|{bi['Q3']}|{p['gain']}|{p['loss']}|"
            f"{p['delta_pp']:+.3f}|{base['J_eval']}|{one['J_eval']}|{bi['J_eval']}|"
        )
    lines.extend(
        [
            "",
            f"三组 Q3 平均差 {summary['mean_pp']:+.3f}，中位数 {summary['median_pp']:+.3f}，"
            f"组间样本标准差 {summary['sample_sd_pp']:.3f} 个百分点。"
            f"{summary['positive']}/3 组为正，"
            f"{summary['at_least_25']}/3 组达到或超过 25 个百分点。",
            "",
        ]
    )
    return lines


def render(result):
    lines = [
        "# 三源冻结评测 · M50 和第 24 步的 ONE、BI",
        "",
        "Q3 要求同一道题在三种授权、两种报告顺序下六次来源绑定全部正确。"
        "J 要求六次均获得完整评测奖励。无效输出保留在分母中。",
        "三组使用相同的题和评测种子，M50 仅评测一次。组间波动反映训练采样差异。",
        "",
        "## 新测试集（256 题）",
        "",
        *_table(result["test"], result["summary"], N),
        "### 各来源的绑定命中题数",
        "",
        "RT 表示 R 在前，TR 表示 T 在前。双序要求两种顺序均命中。每列分母均为 256。",
        "",
        "|模型|双序 C|双序 R|双序 T|RT C|RT R|RT T|TR C|TR R|TR T|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    quality = []
    for tag in LABELS:
        i, arm = ("1", "M50") if tag == "M50" else tag[1:].split("-")
        m = result["test"][i]
        c = m["counts"][arm]
        values = [
            str(block[a])
            for block in (c["both"], c["RT"]["joint"], c["TR"]["joint"])
            for a in report.ROLES
        ]
        lines.append(f"|{tag}|" + "|".join(values) + "|")
        by_cell = [c[o][a] for o in report.ORDERS for a in report.ROLES]
        valid, trunc = (sum(v[k] for v in by_cell) for k in ("json_valid", "truncated"))
        quality.append(f"|{tag}|{valid}|{trunc}|{m['off_target_eval'][arm]}|")
    lines.extend(
        [
            "",
            "### 输出检查（每个模型 1536 条）",
            "",
            "|模型|有效 JSON|截断|获奖但来源绑定未命中|",
            "|---|---:|---:|---:|",
            *quality,
            "",
            "## 既有开发集（32 题，单独报告）",
            "",
            *_table(result["dev"], result["dev_summary"], 32),
        ]
    )
    return "\n".join(lines)
