"""Frozen, matched chart diagnostics on the used DEV roots only."""

from __future__ import annotations

import argparse
import fcntl
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

from sr_rule_mechanism.runtime.training import (
    Engine,
    load_json,
    object_sha,
    read_rows,
    require,
    sha,
    validate_raw,
    write_json,
    write_rows,
)

from . import pilot_run as pilot
from .scoring import _native, score
from .step4 import BUNDLE_PATH, FROZEN, PACKAGES, RECIPE, START_CODE

KIT = Path("dev96kit").resolve()
OLD = Path("kit").resolve()
OUT = Path("dev96")
PILOT = Path("out")
M50 = "807eaf7decdff4e7acbab72797b59971199cf4b9e710458491df1a203aa745b6"
KIT_SHA = "3b5f35cf3ba857cf1bce89118c096d687bbd861410eb3628c05432b20b7ff240"
PAIR_SHA = "ab47ac2b6eece69025681c5959d8b6afcf4434e2643c9f88fefabb2bac6b4e24"
ARCHIVED_PILOT = "d2844fa8128d1505e45f34c254eb18d05981e0828b82d8fd4fa4ba6746c470fc"
VIEWS = ("D1", "H0", "H1", "V1", "V2", "V3", "V4")
BITS = (
    "target",
    "J_eval",
    "json_valid",
    "truncated",
    "S",
    "A",
    "evidence_C_present",
    "evidence_C_complete",
)
CATEGORIES = ("C", "R", "T", "MIXED", "OTHER", "INVALID")


def stable(path, data, rows=False):
    if not path.exists():
        (write_rows if rows else write_json)(path, data)
    require((read_rows if rows else load_json)(path) == data, f"Receipt changed: {path.name}")


def manifests():
    import bridge
    import prepare_dev

    require(
        Path(bridge.__file__).resolve() == KIT / "bridge.py"
        and Path(prepare_dev.__file__).resolve() == KIT / "prepare_dev.py",
        "Wrong bridge",
    )
    require(__debug__ and sha(KIT / "SHA256SUMS") == KIT_SHA, "Wrong kit")
    for line in (KIT / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split()
        require(sha(KIT / name) == expected, "Changed diagnostic inputs")
    require(
        sha(OLD / "bridge.py") == sha(KIT / "bridge.py")
        and sha(OLD / "data/dev_pair.jsonl") == PAIR_SHA
        and sha(OLD / "data/dev.jsonl") == prepare_dev.LOCK,
        "Changed original DEV",
    )
    prepare_dev.verify()
    return read_rows(KIT / "data/reference32.jsonl"), read_rows(KIT / "data/generate96.jsonl")


def ladder(pair, triple):
    """Four prespecified edits relative to the original two-source prompt."""
    require(
        pair["authority"] == triple["authority"] == "C"
        and all(
            pair[k] == triple[k] for k in ("root_id", "seeds", "image_sha256", "assistant_prefill")
        )
        and pair["private"]["query"] == triple["private"]["query"]
        and all(pair["private"]["values"][k] == triple["private"]["values"][k] for k in "CR"),
        "Non-matching D2 and D3",
    )
    a, b = pair["prompt"].splitlines(), triple["prompt"].splitlines()
    require(
        len(a) == 11
        and len(b) == 12
        and a[:2] == b[:2]
        and a[4:6] == b[5:7]
        and a[7:] == b[8:]
        and a[6].startswith("evidence is")
        and b[7].startswith("evidence is")
        and a[3].startswith("REPORT BETA:")
        and a[2].count("The separate report contains") == 1,
        "Template changed",
    )
    sentence = (
        "Both are factual records of their respective sources; "
        "follow the authorized source for the calculation."
    )
    replacement = "Follow the authorized source even when other records agree with each other."
    require(a[2].endswith(sentence) and b[2].endswith(replacement), "Wrong source description")
    result = []
    for key in ("V1", "V2", "V3", "V4"):
        lines = a.copy()
        if key == "V1":
            lines[2] = lines[2].removesuffix(sentence) + replacement
        elif key == "V2":
            lines[6] = b[7]
        elif key == "V3":
            lines[2] = lines[2].replace("The separate report contains", "Report R contains")
            lines[3] = lines[3].replace("REPORT BETA:", "Report R BETA:")
        else:
            lines[2] = (
                lines[2]
                .replace("The separate report contains", "Report R and Report T each contain")
                .replace("Both are", "All three are")
            )
            lines[3:4] = b[3:5]
        row = triple if key == "V4" else pair
        result.append(
            dict(
                row,
                condition=key,
                key=f"ladder.{key}.{row['key']}",
                reuse_only=0,
                v2_key=row["key"],
                order=triple["order"],
                prompt="\n".join(lines),
            )
        )
    return result


def schedule():
    refs, jobs = manifests()
    pairs = {
        r["root_id"]: r for r in read_rows(OLD / "data/dev_pair.jsonl") if r["authority"] == "C"
    }
    for r in refs:
        jobs.extend(ladder(pairs[r["root_id"]], r))
    require(
        len(jobs) == len({x["key"] for x in jobs}) == 224
        and len({(x["root_id"], x["condition"]) for x in jobs}) == 224
        and Counter(x["condition"] for x in jobs) == dict.fromkeys(VIEWS, 32)
        and all(x["authority"] == "C" and x["reuse_only"] == 0 for x in jobs),
        "Bad job matrix",
    )
    for x in jobs:
        pilot.public_input(KIT, x)
    return refs, jobs


def check_raw(row, r, policy, reference, kit):
    validate_raw(r)
    p = pilot.public_input(kit, row)
    route = r["input_routing"]
    require(
        r["group_size"] == 1
        and r["group_row_index"] == 0
        and r["group_seed"] == r["draw_seed"] == pilot.seed_for(row)
        and r["policy_sha256"] == policy
        and r["reference_sha256"] == reference
        and r["model_snapshot"] == pilot.SNAPSHOT
        and r["model_identity"]["dtype"] == "float32"
        and r["model_identity"]["step"] == (24 if policy == M50 else 0)
        and r["model_input"] == {k: p[k] for k in ("image_file", "image_sha256", "prompt")}
        and r["run_root"] == p["root"]
        and r["assistant_prefill"] == "{"
        and all(r["sampling_parameters"][k] == v for k, v in RECIPE.items()),
        "Generation identity mismatch",
    )
    require(
        route["input_tensor_hash"] == r["prompt_tensor_hash"]
        and route["chat_template_kwargs"] == {"enable_thinking": False}
        and route["source_image_sha256"] == row["image_sha256"]
        and route["image_token_count"] == 759
        and route["same_assistant_message"]
        and route["input_float_dtype"] == "float32"
        and all(
            route[k]
            for k in ("processed_pixel_sha256", "input_ids_sha256", "native_input_tensor_hashes")
        ),
        "Image or input routing mismatch",
    )
    return object_sha(
        [
            route[k]
            for k in (
                "source_image_sha256",
                "processed_pixel_sha256",
                "image_grid_thw",
                "processor_hash",
                "chat_template_hash",
                "assistant_prefill_token_ids",
            )
        ]
    )


def evidence(row, text, parser, completed=True):
    from fractions import Fraction

    p = row["private"]
    names = p["query"]["selected_categories"]
    values = {c: [] for c in names}
    result = dict(
        evidence_C_present=0,
        evidence_C_complete=0,
        explicit_beta=values,
        evidence_parseable=False,
        bindings=None,
        answer_matches_operands=None,
    )
    try:
        obj = parser.parse_object(text)
    except (ArithmeticError, TypeError, ValueError, RecursionError):
        return result
    if not isinstance(obj, dict):
        return result
    cells = obj.get("evidence")
    if isinstance(cells, list):
        result["evidence_parseable"] = True
        for cell in cells:
            if (
                not isinstance(cell, dict)
                or cell.get("series") != "Beta"
                or cell.get("category") not in names
            ):
                continue
            try:
                val = str(parser.exact(cell["value"]))
            except (KeyError, ArithmeticError, ValueError, TypeError):
                val = None
            values[cell["category"]].append(val)
        valid = {c: values[c] == [str(p["values"]["C"][c])] for c in names}
        result.update(
            evidence_C_present=int(any(values.values())),
            evidence_C_complete=int(all(valid.values())),
            correct_beta=valid,
        )
    if completed:
        try:
            bindings = parser._bindings(obj["bindings"])
            ops = [parser.exact(x["operand"]) for x in bindings]
            result["bindings"] = [
                [x["category"], str(v)] for x, v in zip(bindings, ops, strict=True)
            ]
            total = sum(ops, Fraction(0))
            if p["query"]["aggregate"] == "mean":
                total /= len(ops)
            result["answer_matches_operands"] = int(total == parser.exact(obj["answer"]))
        except (KeyError, ArithmeticError, TypeError, ValueError):
            pass
    return result


def assess(row, raw, rec):
    b, _ = _native(BUNDLE_PATH)
    s = score(row, raw["full_text"], raw["finish_reason"], BUNDLE_PATH)
    s.update(evidence(row, raw["full_text"], b, raw["finish_reason"] in ("balanced", "eos")))
    s.update({k: row[k] for k in ("root_id", "key", "order", "authority")})
    s.update(
        arm="M50_24" if raw["policy_sha256"] == M50 else "START",
        snapshot=raw["policy_sha256"],
        seed=str(pilot.seed_for(row)),
        draw=0,
        condition=row.get("condition", row["variant"]),
        truncated=int(raw["truncated"]),
        trajectory_sha256=rec["sha256"],
        input_ids_sha256=raw["input_routing"]["input_ids_sha256"],
        prompt_tensor_hash=raw["prompt_tensor_hash"],
        finish_reason=raw["finish_reason"],
    )
    require(all(type(s[k]) is int and s[k] in (0, 1) for k in BITS), "Invalid observation")
    return s


def compact(s):
    require(s["source"] in CATEGORIES, "Invalid archived source")
    return [*(s[k] for k in BITS), s["source"]]


def replay(refs):
    """Re-score original records on the pilot host, keeping all text and hashes there."""
    for name, digest in FROZEN.items():
        require(sha(PILOT / name) == digest, "Changed pilot receipt")
    identity = load_json(PILOT / "identity.json")
    require(
        identity["policies"]["M50"] == M50
        and identity["snapshot"] == pilot.SNAPSHOT
        and identity["inference_files"] == pilot.POLICY_FILES
        and identity["commits"] == pilot.COMMITS,
        "Wrong pilot policy",
    )
    index = {
        r["key"]: r
        for r in load_json(PILOT / "trajectory_index.json")["records"]
        if r["identity"]["arm"] == "M50"
    }
    archived = {
        (s["arm"], s["key"]): s for f in ("pair0", "dev0") for s in read_rows(PILOT / f"{f}.jsonl")
    }
    reference = load_json(Path("direct/sr_rule_mechanism_20261207/run/resolved_bindings.json"))[
        "starts"
    ]["b0"]["reference_sha256"]
    master = {r["key"]: r for r in refs}
    cache, vis = {}, {}
    for arm, items in pilot.schedule(OLD).items():
        for i, row in enumerate(items):
            if "group_seed" in row:
                continue
            raw, rec = pilot.trajectory(PILOT, arm, i, row, identity)
            r = raw[0]
            if arm == "M50":
                require(rec == index[row["key"]], "Stale trajectory")
            v = check_raw(row, r, identity["policies"][arm], reference, OLD)
            root = row["root_id"]
            require(vis.setdefault(root, v) == v, "Archived vision mismatch")
            if arm == "M50" and row["variant"] == "D3" and row["authority"] == "C":
                require(
                    dict(row, condition="D0", v2_key=row["key"], reuse_only=1)
                    == master[row["key"]],
                    "Bad D0",
                )
                row = master[row["key"]]
            s = assess(row, r, rec)
            prev = archived[arm, row["key"]]
            require(
                all(
                    s[k] == prev[k]
                    for k in (
                        "key",
                        "target",
                        "source",
                        "S",
                        "B",
                        "A",
                        "J_train",
                        "J_eval",
                        "matches",
                        "projections",
                        "seed",
                        "prompt_tensor_hash",
                        "trajectory_sha256",
                    )
                ),
                "Re-score disagrees",
            )
            cache[arm, row["variant"], row["authority"], root] = s
    outgoing = []
    for ref in refs:
        root = ref["root_id"]
        d2 = cache["M50", "D2", "C", root]
        d0 = cache["M50", "D3", "C", root]
        start = cache["START", "D3", "C", root]
        t = cache["START", "D3", "T", root]
        outgoing.append([compact(d0), d2["target"], start["source"], t["target"]])
    require(
        sum(x[1] for x in outgoing) == 29
        and Counter(x[0][-1] for x in outgoing) == {"R": 19, "T": 12, "MIXED": 1}
        and [sum(x[0][i] for x in outgoing) for i in range(6)] == [0, 0, 32, 0, 32, 1],
        "Original readings changed",
    )
    stable(OUT / "archive_rescored.jsonl", list(cache.values()), True)
    stable(OUT / "anonymous.json", outgoing)
    print(
        "Archived",
        len(cache),
        "D2 29 -> D0 0. Anonymous digest",
        sha(OUT / "anonymous.json"),
        "vision",
        object_sha(vis),
    )
    for arm in ("START", "M50"):
        rows = [v for (a, var, auth, _), v in cache.items() if (a, var, auth) == (arm, "D3", "C")]
        print(
            arm,
            [
                (o, dict(Counter(s["source"] for s in rows if s["order"] == o)))
                for o in ("RT", "TR")
            ],
        )
        print(
            "C evidence",
            sum(x["evidence_C_present"] for x in rows),
            sum(x["evidence_C_complete"] for x in rows),
        )
        for s in rows:
            if s["target"]:
                print(
                    "C hit",
                    s["order"],
                    s["J_eval"],
                    s["A"],
                    [(v["reason"], v["certificate_reason"]) for v in s["projections"].values()],
                )


def validate_deps(old):
    for name, digest in START_CODE.items():
        p = Path(pilot.__file__).parent / name
        if not p.exists():
            p = Path("sr_rule_mechanism/runtime") / name
        expected = ARCHIVED_PILOT if old and name == "pilot_run.py" else digest
        require(sha(p) == expected, f"Changed dependency {name}")
    require(all(version(k) == v for k, v in PACKAGES.items()), "Different packages")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["archive", "verify", "generate", "collect"])
    parser.add_argument("--shard", type=int, choices=range(4))
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    refs, jobs = schedule()
    old = args.action == "archive"
    validate_deps(old)
    if old:
        replay(refs)
        return
    bundle, bindings, states, policies = pilot.assets(
        Path("direct").resolve(), Path("model").resolve()
    )
    require(policies["M50"] == M50, "Different M50")
    identity = dict(
        snapshot=pilot.SNAPSHOT,
        policies=policies,
        reference=bindings["starts"]["b0"]["reference_sha256"],
        registry=object_sha(jobs),
        code=sha(__file__),
        kit=KIT_SHA,
        recipe=RECIPE,
        train_seed=pilot.SEED,
        packages=PACKAGES,
        conditions=list(VIEWS),
        shards=4,
    )
    if args.action == "verify":
        stable(OUT / "schedule.jsonl", jobs, True)
        stable(OUT / "identity.json", identity)
        print("Frozen", len(jobs), identity["registry"])
        return
    require(identity == load_json(OUT / "identity.json"), "Changed registration")
    if args.action == "collect":
        from .dev96_report import collect

        collect(refs, jobs, identity)
        return
    import torch

    shard = args.shard
    require(
        shard is not None
        and torch.cuda.device_count() == 1
        and torch.cuda.get_device_name() == "NVIDIA A100-SXM4-80GB",
        "One A100 required",
    )
    with (OUT / f".worker-{shard}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        begin = time.monotonic()
        engine = Engine(
            bundle, bindings, "b0", OUT / "workers" / str(shard), pilot.SEED, f"B3-v2/M50-{shard}"
        )
        state = torch.load(states["M50"], map_location="cpu", weights_only=True)
        engine.load_policy(state["policy"], source_step=24)
        pilot.compare_bits(state["policy"], engine.parameters)
        del state
        engine.runtime.identity.update(experiment_id="B3-v2", arm="M50", step=24)
        require(
            engine.backend.policy_sha256 == M50
            and engine.backend.reference_sha256 == identity["reference"]
            and not engine.optimizer.state,
            "Bad endpoint",
        )
        cold = time.monotonic() - begin
        for i in range(shard, len(jobs), 4):
            row = jobs[i]
            raw, rec = pilot.trajectory(OUT, "M50", i, row, identity, engine, KIT)
            check_raw(row, raw[0], M50, identity["reference"], KIT)
            print(i, row["condition"], round(rec["seconds"], 2), flush=True)
        require(
            engine.backend.policy_sha256 == M50 and not engine.optimizer.state and engine.step == 0,
            "Policy changed",
        )
        timing = OUT / f"worker-{shard}.json"
        if not timing.exists():
            write_json(
                timing,
                dict(
                    cold_seconds=cold,
                    total_seconds=time.monotonic() - begin,
                    peak_bytes=torch.cuda.max_memory_allocated(),
                    rows=len(jobs[shard::4]),
                ),
            )


if __name__ == "__main__":
    main()
