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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rep", type=int, choices=m50_repeat.REPS)
    a = ap.parse_args()
    _, ident, train, dev = m50_panel.setup()
    runs = m50_repeat.prepare(ident, train, dev, False)
    for i in m50_repeat.REPS if a.rep is None else (a.rep,):
        collect(runs[i], dev)
    if a.rep is None:
        result = summary({i: load_json(runs[i][0] / "results.json") for i in m50_repeat.REPS})
        dev96.stable(m50_repeat.OUT / "summary.json", result)
        print(result)


if __name__ == "__main__":
    main()
