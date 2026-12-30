"""Read-only paired likelihoods. No sampling, arithmetic targets or optimization."""

import json
import math
import re
from pathlib import Path


def evidence(row, side):
    """Use the same authorized series tag for both value candidates."""
    task = row["private_case"]["task"]
    w = task["world"]
    chart = dict(zip(w["categories"], w["series"]["Beta"], strict=True))
    values = {"C": chart, "X": task["report_beta"]}[side]
    tag = {"C": "Beta", "X": "ReportBeta"}[row["authority"]]
    data = [
        dict(series=tag, category=k, value=str(values[k]))
        for k in task["query"]["selected_categories"]
    ]
    if not all(re.fullmatch("[0-9]{2}", d["value"]) for d in data):
        raise ValueError("unexpected evidence format")
    return json.dumps({"evidence": data}, indent=0, ensure_ascii=False)[1:-2]


def candidate(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False)
    pieces = [tokenizer.decode([i], clean_up_tokenization_spaces=False) for i in ids]
    if "".join(pieces) != text:
        raise ValueError("lossy token alignment")
    digits = {i for m in re.finditer(r'"value": "([0-9]{2})"', text) for i in range(*m.span(1))}
    positions = []
    start = 0
    for i, p in enumerate(pieces):
        if start in digits and len(p) == 1:
            positions.append(i)
        start += len(p)
    if len(positions) != len(digits) or not digits:
        raise ValueError("digit boundary")
    return ids, positions


def compare(forward, pair):
    (a, idx), (b, other) = pair
    if (
        idx != other
        or len(a) != len(b)
        or a == b
        or any(x != y and i not in idx for i, (x, y) in enumerate(zip(a, b, strict=True)))
    ):
        raise ValueError("unmatched candidates")
    first = next(i for i in idx if a[i] != b[i])
    left, right = forward(a), forward(b)
    if len(left) != len(a) or len(right) != len(b) or not all(map(math.isfinite, left + right)):
        raise ValueError("bad scores")
    if max(abs(x - y) for x, y in zip(left[:first], right[:first], strict=True)) > 1e-4:
        raise ValueError("causal prefix changed")
    return dict(
        first=left[first] - right[first],
        digits=sum(left[i] - right[i] for i in idx),
        sequence=sum(left) - sum(right),
        chart=[left[i] for i in idx],
        report=[right[i] for i in idx],
    )


def main():
    import locked
    import torch
    from mm_core import training as ops
    from plan import load, need, read, sha, verify
    from runner import store

    from sr_rule_gemma_pilot import backend, preflight, step

    src = Path.cwd()
    dest = src / "preference"
    parent = src / "pilot"
    folder = parent / "U_B"
    done = load(src / "done.json")
    need(
        done["updates"] == 1
        and done["commit"]
        == sha(folder / "COMMIT.json")
        == "c1b7122dfb15ee22a9499db30e33cbb681ddf95f8245f09ce1a91071597fec92",
        "commit",
    )
    commit = load(folder / "COMMIT.json")
    for file in ["state.pt", "UPDATE.json"]:
        need(sha(folder / file) == commit["files"][file], "checkpoint changed")
    lock, targets = verify(src)
    need(
        dest / "kit" == locked.BASE
        and sha(locked.BASE / "SHA256SUMS")
        == lock["kit"]
        == "2602bcbd84edb4d2c5525de690b279c34894a44b9041f53bf985f2c4860e0e3e",
        "kit",
    )
    dev = [t for t in targets if ".DEV." in t["key"]]
    need([t["key"] for t in dev] == [f"B.DEV.{i:04}" for i in range(64)], "coverage")
    model = backend.open_g0(out=dest / "pilot", model=locked.MODEL, seed=locked.SEED)
    old = load(parent / "protocol.json")
    need(
        preflight.digest(old) == commit["identity"]["protocol_sha256"]
        and model.protocol == dict(old, gpu=model.protocol["gpu"]),
        "protocol",
    )
    state = torch.load(folder / "state.pt", weights_only=True, map_location="cpu")
    need(
        ops.state_hash(state) == load(folder / "UPDATE.json")["restored_state_sha256"]
        and ops.state_hash(state["reference"]) == model.adapter_hash
        and ops.state_hash(state["policy"]) == done["policy"],
        "policy",
    )
    baseline = read(parent / "records.jsonl")
    tests = []
    for t, x in zip(dev, baseline[:64], strict=True):
        key = t["key"]
        path = parent / "traces" / (key + ".pt")
        need(sha(path) == load(path.with_suffix(".json"))["sha256"], "input sha")
        trace = torch.load(path, map_location="cpu", weights_only=True)
        inputs = trace["inputs"]
        need(
            key == trace["key"] == x["key"]
            and preflight.tensor_hash(inputs)
            == x["r"]["prompt_tensor_hash"]
            == model.proof["inputs"][key]["input_tensor_hash"],
            "input",
        )
        pair = [candidate(model.processor.tokenizer, evidence(t, s)) for s in ("C", "X")]
        tests.append(
            (key, t["authority"], t["private_case"]["task"]["query"]["aggregate"], inputs, pair)
        )

    @torch.no_grad()
    def score(test):
        def forward(ids):
            return step._forward(model.model, test[3], ids).tolist()

        return compare(forward, test[4])

    before = [score(t) for t in tests]
    print("reference scores", len(before))
    with step._fork(model.model) as branch, torch.no_grad():
        for k, p in branch.items():
            p.copy_(state["policy"][k])
        need(ops.state_hash(ops.trainable_state(model.model)) == done["policy"], "post weights")
        after = [score(t) for t in tests]
    need(ops.state_hash(ops.trainable_state(model.model)) == model.adapter_hash, "g0 changed")
    rows = [
        dict(key=t[0], side=t[1], operation=t[2], pre=a, post=b)
        for t, a, b in zip(tests, before, after, strict=True)
    ]
    store(
        dest / "result.json",
        dict(
            rows=rows,
            job=model.job,
            gpu=model.protocol["gpu"],
            updates=0,
            draws=0,
            parent=done,
            pre=model.adapter_hash,
            post=done["policy"],
        ),
    )
    print("verified", len(rows), sha(dest / "result.json"))


if __name__ == "__main__":
    main()
