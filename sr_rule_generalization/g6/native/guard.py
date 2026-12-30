"""Check the native control against the matched M50 and reuse the likelihood probe."""

import torch
from plan import load, need, read, sha
from preference import candidate, compare, evidence
from runner import store


def check_masks(root, committed):
    m50 = root.parent / "sr_rule_gemma_step_20261230/pilot/U_B"
    need(
        sha(m50 / "COMMIT.json")
        == "c1b7122dfb15ee22a9499db30e33cbb681ddf95f8245f09ce1a91071597fec92",
        "M50",
    )
    folder = root / ("pilot/U_B" if committed else "mask_audit")
    for file in ("MASKS.jsonl", "CHECK_MASKS.jsonl", "MASK_TEST.json"):
        need(sha(folder / file) == load(m50 / "COMMIT.json")["files"][file], "original masks")
    masks = [x for x in read(folder / "MASKS.jsonl") if x["arm"] == "MZERO_L"]
    need(
        len(masks) == 16
        and sum(x["policy_keep"] for x in masks) == 8
        and sum(any(x["A_used"]) for x in masks) == 4
        and all(
            x["policy_keep"] == int(x["authority"] == "C")
            and x["kl_keep"] == 1
            and x["denominator"] == 128
            for x in masks
        ),
        "wrong mask",
    )
    if committed:
        old = load(m50 / "UPDATE.json")
        new = load(folder / "UPDATE.json")
        need(
            new["policy_sha256"] != old["policy_sha256"]
            and new["arm"] == "MZERO_L"
            and all(
                old[k] == new[k]
                for k in (
                    "reference_sha256",
                    "policy_before_sha256",
                    "group_receipts_sha256",
                    "frozen_base_sha256",
                    "scheduler_calls",
                    "optimizer_calls",
                )
            ),
            "identity",
        )
        rows = read(folder / "TRACES.jsonl")
        need(
            len(rows) == 128
            and all(
                t["native"] == t["masks"]["MZERO_L"]["native"]
                and (masks[t["slot"]]["policy_keep"] or t["native"] == 0)
                for t in rows
            ),
            "policy leak",
        )


@torch.no_grad()
def score_preferences(engine, d):
    results = []
    for key in list(d.jobs)[:64]:
        t = d.meta[key]
        pair = [candidate(engine.processor.tokenizer, evidence(t, s)) for s in ("C", "X")]
        trace = engine.trace(key)

        def forward(ids, inputs=trace["inputs"]):
            import control_step

            return control_step._forward(engine.model, inputs, ids).tolist()

        results.append(dict(key=key, side=t["authority"], score=compare(forward, pair)))
    store(engine.out.parent / "preference.json", dict(rows=results, policy=engine.adapter_hash))
