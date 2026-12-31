"""Collect anonymized legacy observations and native new draws on the generation host."""

from collections import Counter
from pathlib import Path

from sr_rule_mechanism.runtime.training import (
    load_json,
    object_sha,
    read_rows,
    require,
    sha,
)

from . import pilot_run as pilot
from .dev96 import BITS, CATEGORIES, KIT, M50, OUT, VIEWS, assess, check_raw, stable

ARCHIVE = "868df0edddc4c76191b636d6b80bae64a7f9eb177c402684d1f853d35f7fee99"
VISION = "895b4374cde1e1006ec46ba01945ee04546f7a63522b7906c6a24af8efe780c4"


def old_scores(refs, rows):
    require(
        len(refs) == len(rows) == 32 and len({x["root_id"] for x in refs}) == 32,
        "Bad cross-host panel",
    )
    d0, old = [], {}
    for ref, (bits, d2, source, t) in zip(refs, rows, strict=True):
        require(
            all(type(b) is int and b in (0, 1) for b in [*bits[:-1], d2, t])
            and bits[-1] in ("R", "T", "MIXED")
            and source in CATEGORIES,
            "Invalid anonymous score",
        )
        root = ref["root_id"]
        old[root] = dict(D2=d2, START_C=source, START_T=t)
        d0.append(
            dict(zip(BITS, bits[:-1], strict=True))
            | dict(
                root_id=root,
                seed=ref["seeds"][0],
                arm="M50_24",
                draw=0,
                snapshot=M50,
                key=ref["key"],
                condition="D0",
                source=bits[-1],
                order=ref["order"],
                provenance="archive_rescored",
            )
        )
    require(
        sum(r["D2"] for r in old.values()) == 29
        and sum(r["START_T"] for r in old.values()) == 26
        and sum(r["START_C"] == "C" for r in old.values()) == 1,
        "Wrong prior counts",
    )
    return d0, old


def paired(rows, old):
    gains = sum(s["target"] and not old[s["root_id"]]["D2"] for s in rows)
    kept = sum(s["target"] and old[s["root_id"]]["D2"] for s in rows)
    prior = sum(old[s["root_id"]]["D2"] for s in rows)
    return dict(
        n=len(rows),
        prior=prior,
        both=kept,
        gain=gains,
        loss=prior - kept,
        neither=len(rows) - prior - gains,
        hits=kept + gains,
        delta_pp=(kept + gains - prior) * 100 / len(rows),
        sources=dict(Counter(s["source"] for s in rows)),
        bits={key: sum(s[key] for s in rows) for key in BITS},
    )


def previous_dev(refs, old):
    path = Path("step4/dev4.jsonl")
    records = read_rows(path)
    scores = {(s["root_id"], s["arm"], s["authority"]): s for s in records}
    require(len(records) == len(scores) == 192, "Bad endpoints")
    for arm in ("ONE", "BI"):
        parts = [s for i in (0, 1) for s in read_rows(Path(f"step4/{arm}/dev-{i}/scores.jsonl"))]
        require(parts == [s for s in records if s["arm"] == arm], "DEV shard mismatch")
        inputs = sorted((s["key"], s["seed"], s["prompt_tensor_hash"]) for s in parts)
        import hashlib
        import json

        require(
            hashlib.sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
            == "7d2540f0a51d9d9f283c2660655e572d414e787eb0db951e2d6152584f0a07a5",
            "Changed DEV inputs",
        )
    joined = []
    for i, row in enumerate(refs):
        root = row["root_id"]
        q = row["private"]["query"]
        data = dict(
            slot=i,
            root_id=root,
            order=row["order"],
            k=q["k"],
            operation=q["aggregate"],
            **old[root],
        )
        for arm in ("ONE", "BI"):
            data[arm + "_T"] = scores[root, arm, "T"]["target"]
            data[arm + "_C"] = scores[root, arm, "C"]["source"]
        joined.append(data)
    stable(OUT / "step4_paired.jsonl", joined, True)
    gains = [s for s in joined if s["BI_T"] and not s["ONE_T"]]
    require(
        len(gains) == 3 and not any(s["ONE_T"] and not s["BI_T"] for s in joined), "T gains changed"
    )
    print(
        "T gains (START hit,order,k,operation)",
        [(s["START_T"], s["order"], s["k"], s["operation"]) for s in gains],
    )
    for arm in ("ONE", "BI"):
        print(arm, "START,T transitions", Counter((s["START_T"], s[arm + "_T"]) for s in joined))
        for o in ("RT", "TR"):
            print(arm, o, Counter(s[arm + "_C"] for s in joined if s["order"] == o))


def collect(refs, jobs, identity):
    import readout

    require(Path(readout.__file__).resolve() == KIT / "readout.py", "Wrong readout")
    require(sha(OUT / "anonymous.json") == ARCHIVE, "Changed prior scores")
    d0, old = old_scores(refs, load_json(OUT / "anonymous.json"))
    timings = [load_json(OUT / f"worker-{i}.json") for i in range(4)]
    require(all(t["rows"] == 56 for t in timings), "Incomplete shards")
    vis, records, seen = {}, [], set()
    for i, row in enumerate(jobs):
        raw, rec = pilot.trajectory(OUT, "M50", i, row, identity)
        v = check_raw(row, raw[0], M50, identity["reference"], KIT)
        require(vis.setdefault(row["root_id"], v) == v, "New image mismatch")
        s = assess(row, raw[0], rec)
        require(s["input_ids_sha256"] not in seen, "Repeated tokenized prompt")
        seen.add(s["input_ids_sha256"])
        records.append(s)
    require(object_sha(vis) == VISION, "Changed vision inputs relative to D0")
    stable(OUT / "new224.jsonl", records, True)
    four = d0 + [s for s in records if s["condition"] in ("D1", "H0", "H1")]
    stable(OUT / "scores128.jsonl", four, True)
    effects = readout.analyze(readout.read(OUT / "scores128.jsonl"))
    stable(OUT / "effects.json", effects)
    matrix = {}
    for view in ("D0", *VIEWS):
        values = [s for s in d0 + records if s["condition"] == view]
        require(len(values) == 32 and {s["root_id"] for s in values} == set(old), "Missing root")
        matrix[view] = {}
        for order in ("all", "RT", "TR"):
            group = [s for s in values if order == "all" or s["order"] == order]
            matrix[view][order] = paired(group, old)
        a = matrix[view]["all"]
        print(
            view,
            "hits RT TR D2-kept D2-new",
            a["hits"],
            matrix[view]["RT"]["hits"],
            matrix[view]["TR"]["hits"],
            a["both"],
            a["gain"],
            a["sources"],
            a["bits"],
        )
    stable(OUT / "vs_dual.json", matrix)
    print("Paired", effects["result"]["all"]["paired"]["target"])
    print("Patterns", effects["result"]["all"]["D1_H0_H1_target_patterns"])
    print(
        "Verified vision",
        len(vis),
        "new tokens",
        len(seen),
        "peak GiB",
        round(max(t["peak_bytes"] for t in timings) / 2**30, 2),
    )
    previous_dev(refs, old)
