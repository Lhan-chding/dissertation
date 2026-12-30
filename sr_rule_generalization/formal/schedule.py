"""G4F formal schedule. Each evaluation draw is an independent native call."""

from collections import Counter

ARMS = ("M50", "MZERO_C")
SAMPLING = dict(
    do_sample=True,
    top_k=0,
    temperature=1,
    top_p=1,
    num_beams=1,
    max_new_tokens=1536,
    repetition_penalty=1,
)


def need(test, msg):
    if not test:
        raise ValueError(msg)


def schedule(targets, masks, panel):
    index = {x["key"]: x for x in targets}
    need(
        len(index) == len(targets) == 640 and len(masks) == 768 and len(panel) == 512,
        "incomplete panel",
    )
    by_arm = {a: [] for a in ARMS}
    for a in ARMS:
        rows = sorted((m for m in masks if m["arm"] == a), key=lambda x: (x["step"], x["slot"]))
        need(len(rows) == 384, "arm coverage")
        for step in range(1, 25):
            batch = rows[(step - 1) * 16 : step * 16]
            for slot, m in enumerate(batch):
                key = f"B.M50.{step:02}.{slot:02}"
                t = index[key]
                need(
                    m["input_key"] == key
                    and m["step"] == t["step"] == step
                    and m["slot"] == t["slot"] == slot
                    and m["key"] == f"B.{a}.{step:02}.{slot:02}"
                    and t["task"] == "B"
                    and t["block"] == "TRAIN"
                    and m["authority"] == t["authority"]
                    and m["variant"] == t["variant"]
                    and m["policy_keep"] == int(a == "M50" or t["authority"] == "X")
                    and m["kl_keep"] == 1
                    and m["denominator"] == 128
                    and len(t["draw_seeds"]) == 8,
                    "training alignment",
                )
            need(
                Counter(m["authority"] + m["variant"] for m in batch)
                == {"CD": 6, "XD": 6, "CE": 2, "XE": 2},
                "cells",
            )
            by_arm[a].append(batch)
    seen = set()
    evals = []
    for r in panel:
        key, i = r["key"], r["draw"]
        x = index[key]
        need(
            i in (0, 1)
            and (key, i) not in seen
            and x["task"] == "B"
            and x["block"] == "MAIN2"
            and all(x[k] == r[k] for k in ("authority", "root_id", "stratum"))
            and str(x["seeds"][i]) == str(r["draw_seed"]),
            "evaluation alignment",
        )
        seen.add((key, i))
        uid = key + f".d{i}"
        evals.append(dict(x, key=uid, seeds=[str(r["draw_seed"])], source_key=key, draw=i))
    need(
        len({x["seeds"][0] for x in evals}) == 512 and len({x["root_id"] for x in evals}) == 128,
        "eval seeds",
    )
    return index, by_arm, evals
