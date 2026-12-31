"""Reconcile the eight-update pilot with both frozen B24 controls and G4F DEV."""

from collections import Counter

from sr_rule_generalization.diagnosis.support import FROZEN, GEMMA, OUT, classify, group
from sr_rule_generalization.formal.readout import REFERENCE, check_group, check_raw, check_step
from sr_rule_generalization.v4.paired import keyed, load, need, rows, sha, table

ROOT = OUT / "half"
OLD = GEMMA.parents[1] / "sr_rule_gemma_step_20261230/received"
CONDITIONS = ("M50", "half", "MZERO_C")


def read_training():
    path = ROOT / "half"
    done = load(path / "done.json")
    identity = done["identity"]
    need(
        done["step"] == 8
        and identity["experiment"] == "CHALF8_DEV"
        and identity["code"] == sha(ROOT / "LOCK.sha256")
        and identity["origin"] == sha(GEMMA / "registration.json")
        and done["sha"] == sha(path / "train.jsonl"),
        "pilot receipt",
    )
    new = keyed(rows(path / "train.jsonl"), 1024)
    old = keyed(rows(GEMMA / "M50/train.jsonl"), 3072)
    tasks = {t["key"]: t for t in rows(FROZEN)}
    policy, previous = REFERENCE, None
    log, signals = [], []
    for n in range(1, 9):
        folder = path / f"steps/{n:02}"
        proof = check_step(folder, "M50", n, previous, policy, identity)
        log.append(dict(proof, arm="half"))
        traces = rows(folder / "TRACES.jsonl")
        groups = rows(folder / "groups.jsonl")
        need(len(traces) == 128 and len(groups) == 16, "batch")
        for slot, g in enumerate(groups):
            k = g["input_key"]
            need(k == f"B.M50.{n:02}.{slot:02}", "key")
            factor = 0.5 if g["side"] == "C" else 1.0
            need(
                g["policy_scale"] == factor
                and g["policy_keep"] == g["kl_keep"] == 1
                and g["A_used"] == [factor * a for a in g["A_raw"]],
                "policy or KL weight",
            )
            items = [new[k, i] for i in range(8)]
            for i, x in enumerate(items):
                need(
                    x["r"]["prompt_tensor_hash"] == old[k, i]["r"]["prompt_tensor_hash"]
                    and (n > 1 or x == old[k, i]),
                    "input or g0 drift",
                )
            base = old[k, 0]["r"]
            t = dict(
                tasks[k], prompt=base["prompt"], image_sha256=base["model_input"]["image_sha256"]
            )
            credit = check_group(g, items, traces[slot * 8 : slot * 8 + 8], t, policy)
            parsed = [dict(**classify(t, x), text=x["r"]["full_text"]) for x in items]
            signals.append(dict(group(credit, parsed), arm="half"))
        previous, policy = proof["commit"], proof["policy"]
    need(policy == done["policy"], "last policy")
    return identity, log, signals


def outcomes(answers, arm, n, policy, baseline):
    need(len(answers) == 64, "DEV count")
    values = []
    for i, (x, b) in enumerate(zip(answers, baseline, strict=True)):
        k = f"B.DEV.{i:04}"
        side = "CX"[i % 2]
        r = b["r"]
        need(
            b["key"] == x["key"] == k
            and r["prompt_tensor_hash"] == x["r"]["prompt_tensor_hash"]
            and r["prompt"].endswith({"C": "CHART", "X": "REPORT"}[side]),
            "DEV order and input",
        )
        meta = dict(
            key=k,
            block="DEV",
            seeds=[str(r["draw_seed"])],
            authority=side,
            prompt=r["prompt"],
            image_sha256=r["model_input"]["image_sha256"],
            assistant_prefill="{",
        )
        e = check_raw(x, meta, 0, policy)
        values.append(
            dict(
                arm=arm,
                step=n,
                key=k,
                side=side,
                strict=int(all(x["s"][k] == 1 for k in "SBA")),
                **e,
            )
        )
    return values


def paired(a, b):
    need(len(a) == len(b) == 64 and [x["key"] for x in a] == [x["key"] for x in b], "pairing")

    def both(data, metric):
        return {i // 2 for i in range(0, 64, 2) if data[i][metric] and data[i + 1][metric]}

    current = both(a, "c")
    old = both(b, "c")
    return dict(
        arm=a[0]["arm"],
        step=a[0]["step"],
        vs=b[0]["arm"],
        C=sum(x["c"] for x in a[::2]),
        X=sum(x["c"] for x in a[1::2]),
        both=len(current),
        entered=len(current - old),
        exited=len(old - current),
        strict_both=len(both(a, "strict")),
        valid=sum(x["valid"] for x in a),
        known=sum(x["known"] for x in a),
        calc=sum(x["calc"] == "correct" for x in a),
        **{
            f"{s}_{kind}": sum(
                x["c"] - y["c"] == sign for x, y in zip(a[i::2], b[i::2], strict=True)
            )
            for i, s in enumerate("CX")
            for sign, kind in ((1, "gain"), (-1, "loss"))
        },
    )


def main():
    identity, log, signals = read_training()
    dev = [x for x in rows(OLD / "pilot/records.jsonl") if x["key"].startswith("B.DEV.")]
    start = outcomes(dev, "START", 0, REFERENCE, dev)
    all_rows = start.copy()
    summaries = [paired(start, start)]
    for n in (4, 8):
        panels = {}
        for arm in CONDITIONS:
            folder = ROOT / f"{arm}_{n}"
            done = load(folder / "done.json")
            policy = (
                log[n - 1]["policy"]
                if arm == "half"
                else load(GEMMA / arm / f"steps/{n:02}/UPDATE.json")["policy_sha256"]
            )
            need(
                done
                == dict(
                    arm=arm,
                    step=n,
                    identity=identity,
                    policy=policy,
                    sha=sha(folder / "eval.jsonl"),
                ),
                "eval receipt",
            )
            panel = outcomes(rows(folder / "eval.jsonl"), arm, n, policy, dev)
            panels[arm] = panel
            all_rows.extend(panel)
            summaries.append(paired(panel, start))
        summaries.extend(paired(panels["half"], panels[arm]) for arm in ("M50", "MZERO_C"))
    for s in "CX":
        print(s, Counter(r["label"] for r in signals if r["side"] == s))
    for name, data in [
        ("steps", log),
        ("signals", signals),
        ("dev", all_rows),
        ("paired", summaries),
    ]:
        table(ROOT / (name + ".csv"), data)


if __name__ == "__main__":
    main()
