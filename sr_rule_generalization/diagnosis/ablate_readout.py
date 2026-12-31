"""Verify the suffix from the exact half-weight parent, including all native draws."""

from sr_rule_generalization.diagnosis.half_readout import OLD, ROOT, outcomes, paired
from sr_rule_generalization.diagnosis.support import FROZEN, GEMMA, OUT
from sr_rule_generalization.formal.readout import check_group, check_step
from sr_rule_generalization.v4.paired import keyed, load, need, rows, sha, table

RUN = OUT / "test7"


def verify_replay(original, branch, key):
    """Only loss, policy credit and native term can change before the first fork update."""
    allowed = {"advantage_fp32", "native", "loss"}
    need(len(original) == len(branch) == 128, "fork trace coverage")
    for x, y in zip(original, branch, strict=True):
        affected = x["row_id"].rsplit(".", 1)[0] == key
        changed = {k for k in x if x[k] != y[k]}
        need(x.keys() == y.keys() and changed <= (allowed if affected else set()), "trace drift")
        if affected:
            need(y["advantage_fp32"] == y["native"] == 0, "policy leak")


def audit():
    path = RUN / "omit"
    done = load(path / "done.json")
    ident = done["identity"]
    base = ROOT / "half"
    previous = sha(base / "steps/06/COMMIT.json")
    policy = load(base / "steps/06/UPDATE.json")["policy_sha256"]
    need(
        ident
        == dict(
            experiment="omit_new_direct",
            code=sha(RUN / "LOCK.sha256"),
            parent=previous,
            key="B.M50.07.04",
            steps=[7, 8],
        )
        and done["sha"] == sha(path / "train.jsonl"),
        "fork",
    )
    data = keyed(rows(path / "train.jsonl"), 256)
    original = keyed(rows(base / "train.jsonl"), 1024)
    tasks = {t["key"]: t for t in rows(FROZEN)}
    for n in (7, 8):
        folder = path / f"steps/{n:02}"
        proof = check_step(folder, "M50", n, previous, policy, ident)
        traces = rows(folder / "TRACES.jsonl")
        if n == 7:
            verify_replay(rows(base / "steps/07/TRACES.jsonl"), traces, ident["key"])
        credits = rows(folder / "groups.jsonl")
        parent = rows(base / f"steps/{n:02}/groups.jsonl")
        need(len(credits) == 16 and len(traces) == 128, "batch")
        for slot, g in enumerate(credits):
            k = g["input_key"]
            need(k == f"B.M50.{n:02}.{slot:02}", "slot")
            before = parent[slot]
            omit = k == ident["key"]
            scale = 0.0 if omit else before["policy_scale"]
            need(
                g["policy_scale"] == scale
                and g["policy_keep"] == int(not omit)
                and g["kl_keep"] == 1
                and g["A_used"] == [scale * v for v in g["A_raw"]],
                "only one deletion",
            )
            raw = original[k, 0]["r"]
            t = dict(
                tasks[k], prompt=raw["prompt"], image_sha256=raw["model_input"]["image_sha256"]
            )
            items = [data[k, i] for i in range(8)]
            check_group(g, items, traces[slot * 8 : slot * 8 + 8], t, policy)
            need(
                all(
                    x["r"]["prompt_tensor_hash"] == original[k, i]["r"]["prompt_tensor_hash"]
                    for i, x in enumerate(items)
                ),
                "input changed",
            )
            if n == 7:
                need(
                    items == [original[k, i] for i in range(8)]
                    and g["J"] == before["J"]
                    and g["A_raw"] == before["A_raw"],
                    "history changed",
                )
        previous, policy = proof["commit"], proof["policy"]
    need(done["policy"] == policy, "fork endpoint")
    return ident, policy


def main():
    identity, policy = audit()
    dev = [x for x in rows(OLD / "pilot/records.jsonl") if x["key"].startswith("B.DEV.")]
    panels = {}
    for arm, n, p in (
        ("half", 6, ROOT / "half"),
        ("M50", 6, GEMMA / "M50"),
        ("omit", 8, None),
        ("half", 8, ROOT / "half"),
        ("M50", 8, GEMMA / "M50"),
    ):
        folder = (ROOT if n == 8 and arm != "omit" else RUN) / f"{arm}_{n}"
        h = load(p / f"steps/{n:02}/UPDATE.json")["policy_sha256"] if p else policy
        done = load(folder / "done.json")
        need(
            done["policy"] == h
            and done["sha"] == sha(folder / "eval.jsonl")
            and (folder.parent == ROOT or done["identity"] == identity),
            "evaluation",
        )
        panels[arm, n] = outcomes(rows(folder / "eval.jsonl"), arm, n, h, dev)
    table(RUN / "dev.csv", [x for a in panels.values() for x in a])
    table(
        RUN / "paired.csv",
        [
            paired(panels[a, n], panels[b, n])
            for n, a, b in (
                (6, "M50", "M50"),
                (6, "half", "M50"),
                (8, "omit", "half"),
                (8, "omit", "M50"),
                (8, "half", "M50"),
            )
        ],
    )


if __name__ == "__main__":
    main()
