"""Extend the registered M50 repeat inputs through update 24, preserving the first four."""

from collections import Counter
from pathlib import Path
from shutil import copyfile

from sr_rule_mechanism.runtime.training import load_json, object_sha, read_rows, require, sha

from . import dev96, pilot_run, retained, step4
from . import m50_panel as panel
from . import m50_repeat as repeats

OUT = Path("m50full").resolve()
FIRST = 5
LAST = 24
REPS = repeats.REPS
ARMS = repeats.ARMS


def extend(bundle, train, dev):
    import build

    require(
        Path(build.__file__).resolve() == step4.KIT / "build.py"
        and sha(build.__file__) == retained.BUILD_SHA,
        "Wrong input generator",
    )
    image_dir = OUT / "data/img"
    image_dir.mkdir(parents=True, exist_ok=True)
    seen = {p.stem for p in (step4.KIT / "data/img").glob("*.png")}
    for file in (
        retained.OUT / "schedule.jsonl",
        step4.KIT / "data/dev.jsonl",
        step4.KIT / "data/train.jsonl",
    ):
        for row in read_rows(file):
            seen.update((row["image_sha256"], object_sha(row["private"]["world"]["series"])))
    for row in train + dev:
        name = row["image_sha256"] + ".png"
        if not (image_dir / name).exists():
            copyfile(repeats.BASE / "data/img" / name, image_dir / name)
        seen.update((row["image_sha256"], object_sha(row["private"]["world"]["series"])))
    extra = []
    # Keep the original world/slot seed namespace, continuing at root 024.
    with repeats.scope(OUT, dict(run=panel.RUN)):
        for s in range(FIRST - 1, LAST):
            rows = []
            for j in range(6):
                st, order, masks = panel.plan(s, j)
                base = panel.material(build, bundle, "train", 6 * s + j, st, seen)
                for a, mask in masks.items():
                    row = panel.make(build, base, "train", order, a)
                    rows.append(dict(row, policy_keep=mask, kl_keep=1, step=s + 1))
            rows.sort(key=lambda r: build.seed(panel.RUN, "slot", r["key"]))
            extra.extend(dict(r, slot=i) for i, r in enumerate(rows))
    dev96.stable(OUT / "extra.jsonl", extra, True)


def validate(train, dev):
    require(len(train) == LAST * 16 and len(dev) == 192, "Wrong panel size")
    all_rows = train + dev
    require(len({r["key"] for r in all_rows}) == len(all_rows), "Duplicate group")
    for key in ("image_sha256", "root_id"):
        require(len({r[key] for r in all_rows}) == LAST * 6 + 32, "Repeated world")
    require(
        len({object_sha(r["private"]["world"]["series"]) for r in all_rows}) == LAST * 6 + 32,
        "Repeated values",
    )
    for s in range(LAST):
        rows = train[s * 16 : (s + 1) * 16]
        require(
            all((r["step"], r["slot"], r["kl_keep"]) == (s + 1, i, 1) for i, r in enumerate(rows)),
            "Bad slot",
        )
        for j in range(6):
            st, order, masks = panel.plan(s, j)
            group = [r for r in rows if r["root_id"] == f"B3M50F1_train_{6 * s + j:03d}"]
            require(
                len(group) == len(masks)
                and {r["authority"]: r["policy_keep"] for r in group} == masks
                and all(
                    r["order"] == order
                    and r["stratum"] == f"k{2 + st % 2}_{('sum', 'mean')[st // 2]}"
                    for r in group
                )
                and len({object_sha(r["private"]) for r in group}) == 1
                and len({tuple(r["prompt"].splitlines()[2:]) for r in group}) == 1,
                "Changed authority plan",
            )
    for a, counts in (("ONE", (36, 72, 0)), ("BI", (36, 36, 36))):
        for order in ("RT", "TR"):
            n = Counter(
                r["authority"] for r in train if r["order"] == order and r["policy_keep"][a]
            )
            require(tuple(n[k] for k in "CRT") == counts, "Wrong exposure")
    for row in all_rows:
        require(
            row["variant"] == "D3"
            and "REPORT BETA:" in row["prompt"]
            and "Report T BETA:" in row["prompt"],
            "Changed wording",
        )
        pilot_run.public_input(OUT, row)


def setup(freeze=False):
    assets, ident, train, dev = panel.setup()
    parents = repeats.prepare(ident, train, dev, False)
    if freeze:
        extend(assets[0], train, dev)
    full = train + read_rows(OUT / "extra.jsonl")
    validate(full, dev)
    schedules = repeats.schedules(full, dev)
    plans = {}
    for rep, rows in schedules.items():
        source, cfg, old = parents[rep]
        require(rows[:64] == old, "Changed four-step history")
        fork = load_json(source / "fork.json")
        require(
            all(fork[k] == v for k, v in cfg.items() if k != "policies")
            and fork["policies"]["M50"] == dev96.M50,
            "Wrong parent",
        )
        dest = OUT / f"r{rep}"
        if freeze:
            dest.mkdir(exist_ok=True)
            dev96.stable(dest / "train.jsonl", rows, True)
        require(rows == read_rows(dest / "train.jsonl"), "Changed seeds")
        plans[str(rep)] = dict(parent=object_sha(fork), train=object_sha(rows))
    plan = dict(
        repeats=plans,
        first=FIRST,
        last=LAST,
        dev=object_sha(dev),
        source=sha(__file__),
        recipe=ident["recipe"],
        primary=ident["primary"],
        reference=ident["reference"],
    )
    if freeze:
        dev96.stable(OUT / "dev.jsonl", dev, True)
        dev96.stable(OUT / "plan.json", plan)
    require(
        plan == load_json(OUT / "plan.json") and dev == read_rows(OUT / "dev.jsonl"),
        "Changed experiment",
    )
    return assets, plan, schedules, dev


if __name__ == "__main__":
    _, plan, schedules, dev = setup(True)
    print("Frozen", object_sha(plan), len(schedules), len(schedules[1]), len(dev))
