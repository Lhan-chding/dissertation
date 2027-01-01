"""Seal an unseen, balanced test panel before accessing any model generations."""

from collections import Counter
from pathlib import Path

from sr_rule_mechanism.runtime.training import load_json, object_sha, read_rows, require, sha

from . import dev96, m50_full_panel, m50_panel, m50_repeat, pilot_run, retained, step4

OUT = Path("m50test256").resolve()
RUN = "B3-M50-test256-v1"
N = 256
CELLS = [(order, a) for order in ("RT", "TR") for a in "CRT"]
SOURCES = (
    "kit/data/train.jsonl",
    "kit/data/dev.jsonl",
    "kit/data/dev_pair.jsonl",
    "kit/data/main.jsonl",
    "kit/data/probes.jsonl",
    "kit/data/B_scorer_check.jsonl",
    "dev96kit/data/v2_dev.jsonl",
    "dev96kit/data/reference32.jsonl",
    "dev96kit/data/generate96.jsonl",
    "dev96/schedule.jsonl",
    "g8kit/inputs/used_DEV_C32.jsonl",
    "retained/schedule.jsonl",
    "m50temperature/jobs.jsonl",
    "m50fork/train.jsonl",
    "m50fork/dev.jsonl",
    "m50full/extra.jsonl",
    "m50full/dev.jsonl",
    *(f"m50full/r{i}/train.jsonl" for i in m50_repeat.REPS),
)


def fingerprints(private):
    series = private["world"]["series"]
    return {"chart": object_sha(series), "beta": object_sha(series["Beta"])}


def previous():
    # Four-step repeats are the verified prefixes of the full training inputs.
    seen = {k: set() for k in ("root", "image", "chart", "beta", "seed")}
    sources = {}
    for name in SOURCES:
        path = Path(name)
        sources[name] = sha(path)
        for item in read_rows(path):
            r = item.get("row", item)
            if "private_case" in r:
                p = r["private_case"]["task"]
                seen["root"].add(p["root_id"])
            else:
                p = r["private"]
                seen["root"].add(r["root_id"])
                seen["image"].add(r["image_sha256"])
                for seed in r.get("seeds", [r.get("group_seed")]):
                    seen["seed"].add(int(seed) & 0xFFFFFFFF)
            for k, value in fingerprints(p).items():
                seen[k].add(value)
    for folder in (
        "kit/data/img",
        "dev96kit/data/img",
        "g8kit/inputs/img",
        "retained/data/img",
        "m50fork/data/img",
        "m50full/data/img",
    ):
        seen["image"].update(p.stem for p in Path(folder).glob("*.png"))
    return seen, dict(files=sources, unique={k: len(v) for k, v in seen.items()})


def conflict(p):
    cats = p["world"]["categories"]
    q = p["query"]
    cells = p["values"]
    if any(len({cells[a][c] for a in "CRT"}) != 3 for c in cats):
        return False
    sums = [sum(cells[a][c] for c in q["selected_categories"]) for a in "CRT"]
    # The unchanged grid is divisible by both 2 and 3. All means are exact integers.
    return len(set(sums)) == 3 and (
        q["aggregate"] == "sum" or all(total % q["k"] == 0 for total in sums)
    )


def admit(block, seen):
    first = block[0]
    if not conflict(first["private"]):
        return "ambiguous"
    ids = dict(root=first["root_id"], image=first["image_sha256"], **fingerprints(first["private"]))
    for k, v in ids.items():
        if v in seen[k]:
            return k
    seeds = {pilot_run.seed_for(r) & 0xFFFFFFFF for r in block[:3]}
    if len(seeds) != 3 or not seeds.isdisjoint(seen["seed"]):
        return "seed"
    for k, v in ids.items():
        seen[k].add(v)
    seen["seed"].update(seeds)
    return None


def create(build, bundle, seen):
    (OUT / "data/img").mkdir(parents=True, exist_ok=True)
    blocked = {k: v.copy() for k, v in seen.items()}
    rejected = []
    rows = []
    with m50_repeat.scope(OUT, dict(run=RUN)):
        for i in range(N):
            for offset in range(32):
                candidate = i + N * offset
                # All rejections are recorded before a single model call.
                base = m50_panel.material(build, bundle, "test", candidate, i % 4, set())
                group = [m50_panel.make(build, base, "test", o, a) for o, a in CELLS]
                reason = admit(group, blocked)
                if reason is None:
                    rows.extend(group)
                    break
                rejected.append(dict(candidate=candidate, reason=reason))
            else:
                raise ValueError("Exhausted deterministic test candidates")
    dev96.stable(OUT / "test.jsonl", rows, True)
    dev96.stable(OUT / "exclusions.json", rejected)


def validate_block(block, i, build):
    first = block[0]
    p = first["private"]
    k, op = 2 + i % 2, ("sum", "mean")[(i % 4) // 2]
    require(
        [(r["order"], r["authority"]) for r in block] == CELLS
        and (p["query"]["k"], p["query"]["aggregate"]) == (k, op)
        and all(
            r["root_id"] == first["root_id"]
            and r["stratum"] == f"k{k}_{op}"
            and r["private"] == p
            and r["image_sha256"] == first["image_sha256"]
            and r["variant"] == "D3"
            and r["assistant_prefill"] == "{"
            and r["condition"] == r["order"]
            and "group_seed" not in r
            and r["seeds"] == [str(build.seed("eval", r["root_id"], r["authority"], 0))]
            for r in block
        ),
        "Changed test inputs",
    )
    for group in (block[:3], block[3:]):
        lines = [r["prompt"].splitlines() for r in group]
        require(
            len({tuple(x[:1] + x[2:]) for x in lines}) == 1 and len({x[1] for x in lines}) == 3,
            "Authority leak",
        )
    for u, v in zip(block[:3], block[3:], strict=True):
        x, y = u["prompt"].splitlines(), v["prompt"].splitlines()
        require(
            len(x) == 12
            and x[3].startswith("REPORT BETA: ")
            and x[4].startswith("Report T BETA: ")
            and x[:3] + x[3:5][::-1] + x[5:] == y,
            "Changed report names or order",
        )
    pilot_run.public_input(OUT, first)


def setup(freeze=False):
    import build

    require(
        Path(build.__file__).resolve() == step4.KIT / "build.py"
        and sha(build.__file__) == retained.BUILD_SHA,
        "Wrong generator",
    )
    assets, full, _, _ = m50_full_panel.setup()
    seen, history = previous()
    if freeze and not (OUT / "plan.json").exists():
        create(build, assets[0], seen)
    rows = read_rows(OUT / "test.jsonl")
    rejected = load_json(OUT / "exclusions.json")
    require(len(rows) == len({r["key"] for r in rows}) == N * 6, "Missing test rows")
    offsets = Counter()
    for reject in rejected:
        index = reject["candidate"] % N
        require(reject["candidate"] == index + offsets[index] * N, "Changed exclusion order")
        offsets[index] += 1
    for i in range(N):
        block = rows[6 * i : 6 * i + 6]
        expected = f"B3M50F1_test_{i + N * offsets[i]:03d}"
        require(block[0]["root_id"] == expected, "Unregistered test root")
        validate_block(block, i, build)
        require(admit(block, seen) is None, "Test overlap or ambiguous answers")
    plan = dict(
        run=RUN,
        full_plan=object_sha(full),
        reference=full["reference"],
        recipe=full["recipe"],
        rows=object_sha(rows),
        roots=N,
        requests=N * 6,
        unique_seeds=3 * N,
        strata=dict(Counter(r["stratum"] for r in rows[::6])),
        history=history,
        exclusions=rejected,
        source=sha(__file__),
        generator=retained.BUILD_SHA,
        primary="BI minus ONE both-order Q3 on the same 256 frozen roots",
    )
    if freeze:
        dev96.stable(OUT / "plan.json", plan)
    require(plan == load_json(OUT / "plan.json"), "Changed test registration")
    return assets, plan, rows


if __name__ == "__main__":
    _, plan, rows = setup(True)
    print(
        "Frozen",
        object_sha(plan),
        len(rows),
        plan["strata"],
        plan["history"]["unique"],
        "rejected",
        len(plan["exclusions"]),
    )
