"""Validate repeats against the original M50 draws and summarize paired deltas."""

import argparse
from statistics import mean, median, stdev

from sr_rule_mechanism.runtime.training import load_json, read_rows, require

from . import dev96, m50_compare, m50_fork, m50_observe, m50_panel, m50_repeat, m50_report, step4


def collect(run, dev):
    dest, cfg, train = run
    orig = m50_repeat.BASE
    pixels = {}
    step4.KIT = orig
    _, _, scores = m50_observe.analyze(load_json(orig / "fork.json"), "M50", dev, pixels=pixels)
    require(scores == read_rows(orig / "observed/M50.jsonl"), "Changed baseline")
    with m50_repeat.scope(dest, cfg):
        m50_panel.validate(train, dev)
        step4.KIT = dest
        reg, _ = m50_fork.registration(cfg, train, False)
        genesis = load_json(orig / "BI/genesis.json")
        training = {}
        for arm in m50_repeat.ARMS:
            require(load_json(dest / arm / "genesis.json") == genesis, "Different initialization")
            training[arm] = m50_compare.training_arm(reg, train, arm)
            _, _, draws = m50_observe.analyze(reg, arm, dev, pixels=pixels)
            scores.extend(draws)
        for i, (x, y) in enumerate(zip(training["ONE"], training["BI"], strict=True)):
            fields = (
                "group_seed",
                "seed",
                "key",
                "prompt_tensor_hash",
                "slot",
                "draw",
                "reference_sha256",
            )
            if i < 128:
                fields += ("trajectory_sha256", "full_text", "target", "J_train", "adv_raw")
            require(all(x[k] == y[k] for k in fields), "Unpaired training")
        usage = m50_report.train_summary(training["ONE"] + training["BI"])
        metrics = m50_report.summarize(scores)
        dev96.stable(dest / "scores.jsonl", scores, True)
        dev96.stable(dest / "training.json", usage)
        dev96.stable(dest / "results.json", metrics)
        print(cfg["repeat"], metrics["primary"])


def summary(metrics):
    require(set(metrics) == set(m50_repeat.REPS), "Missing repeat")
    deltas = []
    for i in m50_repeat.REPS:
        m = metrics[i]["primary"]
        require(
            sum(m[k] for k in ("both", "neither", "gain", "loss")) == 32
            and m["BI"] == m["gain"] + m["both"]
            and m["ONE"] == m["loss"] + m["both"]
            and m["delta_pp"] == 100 * (m["BI"] - m["ONE"]) / 32,
            "Wrong paired counts",
        )
        deltas.append(m["delta_pp"])
    return dict(
        deltas_pp=deltas,
        mean_pp=mean(deltas),
        median_pp=median(deltas),
        sample_sd_pp=stdev(deltas),
        positive=sum(x > 0 for x in deltas),
        at_least_25=sum(x >= 25 for x in deltas),
    )


def render(metrics, result):
    lines = [
        "# 固定 M50 起点的三组训练采样重复",
        "",
        "每组 32 道相同开发题。Q3 要求两种报告顺序下六次授权都选对来源。J 要求六次均获评测奖励。",
        "新增与丢失按同题 BI 相对 ONE 计算。差值单位为百分点。",
        "",
        "|组别|ONE Q3|BI Q3|新增|丢失|差值|ONE J|BI J|",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i in m50_repeat.REPS:
        m = metrics[i]["primary"]
        one, bi = (metrics[i]["counts"][arm]["both"]["J_eval"] for arm in m50_repeat.ARMS)
        lines.append(
            f"|r{i}|{m['ONE']}|{m['BI']}|{m['gain']}|{m['loss']}|{m['delta_pp']:+.3f}|{one}|{bi}|"
        )
    lines.extend(
        [
            "",
            f"三组中 {result['positive']}/3 为正向。"
            f"{result['at_least_25']}/3 达到或超过原来的 25 个百分点。",
            f"新三组平均差 {result['mean_pp']:+.3f}。中位数 {result['median_pp']:+.3f}。"
            f"组间样本标准差 {result['sample_sd_pp']:.3f} 个百分点。",
            "",
            "原实验的 ONE 0/32 和 BI 8/32 仅供参照。"
            "仅更换训练组采样种子。原起点、题面、温度 1.0 与评测种子固定。",
            "各组共享 32 道题。分项结果见各组 results.json 和 training.json。",
        ]
    )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", type=int, choices=m50_repeat.REPS)
    a = ap.parse_args()
    _, ident, train, dev = m50_panel.setup()
    runs = m50_repeat.prepare(ident, train, dev, False)
    for i in m50_repeat.REPS if a.rep is None else (a.rep,):
        collect(runs[i], dev)
    if a.rep is None:
        metrics = {i: load_json(runs[i][0] / "results.json") for i in m50_repeat.REPS}
        result = summary(metrics)
        report = m50_repeat.OUT / "SUMMARY_zh.md"
        text = render(metrics, result)
        if not report.exists():
            tmp = report.with_suffix(".tmp")
            tmp.write_text(text, encoding="utf-8")
            tmp.replace(report)
        require(report.read_text(encoding="utf-8") == text, "Different summary")
        dev96.stable(m50_repeat.OUT / "summary.json", result)
        print(result)


if __name__ == "__main__":
    main()
