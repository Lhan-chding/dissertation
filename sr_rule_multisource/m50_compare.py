"""Read the sealed M50 fork without modifying the registered trainer or scoring rules."""

from sr_rule_mechanism.runtime.training import load_json, read_rows, require

from . import dev96, m50_fork, m50_observe, m50_panel, m50_report, step4


def checked_step(arm, step, rows, scores, traces):
    require(len(rows) == 16 and len(scores) == len(traces) == 128, "Missing training records")
    result = []
    for i, (s, t) in enumerate(zip(scores, traces, strict=True)):
        slot, draw = divmod(i, 8)
        row = rows[slot]
        require(
            (s["arm"], s["step"], s["slot"], s["draw"]) == (arm, step, slot, draw)
            and s["request_id"] == t["row_id"]
            and s["adv_used"] == t["advantage"] == s["adv_raw"] * row["policy_keep"][arm]
            and s["policy_keep"] == row["policy_keep"][arm]
            and all(s[k] == row[k] for k in ("key", "group_seed", "order", "authority")),
            "Incorrect training trace",
        )
        result.append(m50_observe.observation(s))
    return result


def training_arm(reg, train, arm):
    path = m50_panel.OUT / arm
    markers, commit = step4.chain(path, m50_fork.branch(reg, arm))
    require(
        len(markers) == 4 and m50_fork.endpoint(reg, arm)["previous"] == commit,
        "Incomplete branch",
    )
    result = []
    for n in range(4):
        folder = path / f"step-{n + 1:03d}"
        result.extend(
            checked_step(
                arm,
                n + 1,
                train[n * 16 : (n + 1) * 16],
                read_rows(folder / "SCORES.jsonl"),
                read_rows(folder / "TRACES.jsonl"),
            )
        )
    return result


def main():
    _, ident, train, dev = m50_panel.setup()
    out = m50_panel.OUT
    step4.KIT = out
    reg, _ = m50_fork.registration(ident, train, False)
    require(
        load_json(out / "ONE/genesis.json") == load_json(out / "BI/genesis.json"),
        "Different initialization",
    )
    one, bi = (training_arm(reg, train, arm) for arm in ("ONE", "BI"))
    for x, y in zip(one[:128], bi[:128], strict=True):
        fields = ("trajectory_sha256", "full_text", "target", "J_train", "adv_raw")
        require(all(x[k] == y[k] for k in fields), "Different step-one samples")
    training = m50_report.train_summary(one + bi)
    scores, pixels = [], {}
    for arm in m50_report.ARMS:
        _, _, draws = m50_observe.analyze(reg, arm, dev, pixels=pixels)
        scores.extend(draws)
    metrics = m50_report.summarize(scores)
    dev96.stable(out / "scores.jsonl", scores, True)
    dev96.stable(out / "training.json", training)
    dev96.stable(out / "results.json", metrics)
    print(metrics["primary"])


if __name__ == "__main__":
    main()
