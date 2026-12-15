"""Frozen free-generation panels. Each shard is restartable at individual draw boundaries."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import sys
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from sr_rule_mechanism.runtime import queue, scorer
from sr_rule_mechanism.runtime.training import canonical, object_sha, validate_raw
from sr_rule_mechanism.runtime.training_backend import Engine

from .common import BUNDLE, CAMPAIGN, OLD, RUN, SEED, TASKS, read, records, require, save, sha


def _selection_source(selection, names, chart, alternate):
    if chart == alternate:
        return "equivalent"
    if (
        not isinstance(selection, list)
        or not all(type(x) is str for x in selection)
        or len(selection) != len(chart)
        or len(set(selection)) != len(chart)
        or not set(selection) <= set(names)
    ):
        return "INVALID"
    picked = set(selection)
    return "C" if picked == chart else "X" if picked == alternate else "OTHER"


def _binding_source(task, obj, exact):
    selected, world = task["query"]["selected_categories"], task["world"]
    chart = dict(zip(world["categories"], world["series"]["Beta"], strict=True))
    report = task["report_beta"]
    if all(exact(chart[c]) == exact(report[c]) for c in selected):
        return "equivalent"
    entries = obj.get("bindings")
    if not isinstance(entries, list) or len(entries) != len(selected):
        return "INVALID"
    observed = {}
    try:
        for entry in entries:
            if (
                not isinstance(entry, dict)
                or set(entry) != {"category", "operand"}
                or entry["category"] not in selected
                or entry["category"] in observed
            ):
                return "INVALID"
            observed[entry["category"]] = exact(entry["operand"])
    except (ValueError, TypeError, ArithmeticError):
        return "INVALID"
    if all(observed[c] == exact(chart[c]) for c in selected):
        return "C"
    if all(observed[c] == exact(report[c]) for c in selected):
        return "X"
    if all(observed[c] in (exact(chart[c]), exact(report[c])) for c in selected):
        return "MIXED"
    return "OTHER"


def classify(private_case, text, finish_reason, score):
    """Compare final fields and induced sets independently, retaining unknowns in n."""
    # The production scorer has already imported both exact parsers from the pinned bundle.
    import task_b_core
    from sr_f6 import measurement

    task = private_case["task"]
    complete = finish_reason in ("balanced", "eos")
    target = int(score["c_strict"])
    if private_case.get("task_name") == "B_VALUES":
        try:
            obj = task_b_core.parse_object(text) if complete else {}
        except (ValueError, TypeError, ArithmeticError, RecursionError):
            obj = {}
        source = _binding_source(task, obj, task_b_core.exact)
        result = dict(source=source, target=target)
    else:
        obj = (measurement.parse(text)["object"] or {}) if complete else {}
        boundary, better, r = task["boundary"], set(task["strictly_better"]), task["r"]
        names = task["world"]["categories"]
        order = private_case["audit"]["list_order"]
        chart = better | set(boundary[:r])
        alternate = better | set([name for name in order if name in boundary][:r])
        source = _selection_source(obj.get("selected"), names, chart, alternate)
        evidence = obj.get("evidence")
        induced = None
        if isinstance(evidence, list):
            seen = [
                e["category"]
                for e in evidence
                if isinstance(e, dict)
                and e.get("series") == "Alpha"
                and e.get("category") in boundary
            ]
            if len(seen) == len(boundary) and set(seen) == set(boundary):
                induced = sorted(better | set(seen[:r]))
        evidence_source = _selection_source(induced, names, chart, alternate)
        result = dict(source=source, evidence_source=evidence_source, target=target)
    authority = "C" if private_case["authority"] == "chart" else "X"
    require(
        source == "equivalent" or int(source == authority) == target,
        "Independent source oracle disagrees with strict target",
    )
    return result


@lru_cache(maxsize=1)
def _legacy_fields():
    # Historical module prepends its own bundled dependency paths. Do not leave those
    # ahead of the authenticated native runtime for subsequent generation calls.
    path = BUNDLE / "reference/cluster_sources/locked_dependencies/legacy_files/score_eval.py"
    spec = importlib.util.spec_from_file_location("srrf_legacy_score_eval", path)
    module = importlib.util.module_from_spec(spec)
    original_path = list(sys.path)
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = original_path
    return module.fields


def _legacy_score(case, raw):
    # The older field scorer expects the authorized gold inside task, with operands
    # in selected order. New list cases keep the original chart gold in that slot.
    task, gold = case["task"], case["gold"]
    names, beta = task["world"]["categories"], task["world"]["series"]["Beta"]
    selected = gold["selected"]
    authorized = dict(
        task,
        gold=dict(
            selected=selected,
            answer=gold["answer"],
            operands=[beta[names.index(x)] for x in selected],
        ),
    )
    return _legacy_fields()(raw["full_text"], authorized, case["audit"], raw["finish_reason"])


def _map_score(task, authority, text, finish_reason):
    alternative = {"A": "list", "B": "report"}[task]
    word = text.strip()
    source = (
        {"chart": "C", alternative: "X"}.get(word, "INVALID")
        if finish_reason == "eos"
        else "INVALID"
    )
    target = int(source == authority)
    return dict(
        source=source,
        target=target,
        c_strict=target,
        c_known=source != "INVALID",
        finish_reason=finish_reason,
        reason=None if source != "INVALID" else "EXPECTED_ONE_SOURCE_WORD",
    )


def _score(req, item, raw):
    text, finish = raw["full_text"], raw["finish_reason"]
    if req["panel"] == "MAP_ONLY":
        return _map_score(req["task"], req["authority"], text, finish)
    case = item["private_case"]
    score = scorer.score_response(text, case, finish, bundle=BUNDLE)
    score.update(classify(case, text, finish, score))
    if req["panel"].startswith("BRIDGE_"):
        score["legacy"] = _legacy_score(case, raw)
    return score


def folder(row, shard):
    return (
        RUN
        / "evaluation"
        / row["panel"]
        / row["task"]
        / row["parent"]
        / row["arm"]
        / f"{int(row['step']):02d}"
        / f"shard-{shard:02d}"
    )


def _state(row, state_path, bindings):
    task, parent, arm, panel = (row[k] for k in ("task", "parent", "arm", "panel"))
    step = int(row["step"])
    if panel.startswith("BRIDGE_"):
        require(
            parent == "legacy_b0" and arm in ("T1_11031", "T1_11032") and step == 24,
            "Unregistered historical bridge",
        )
        legacy = bindings["legacy_states"][arm.split("_")[1] + "/T1/24"]
        path, policy, digest = (
            Path(legacy["state_path"]),
            legacy["policy_sha256"],
            legacy["file_sha256"],
        )
        reference, parent = legacy["reference_sha256"], "b0"
    else:
        path = Path(state_path)
        post = panel == "E1_FREE" and not arm.endswith("_PRE")
        if post:
            require(
                path.resolve() == (RUN / "mechanism/e1" / arm / "state.pt").resolve(),
                "Wrong E1 state path",
            )
            marker = read(path.with_name("RECEIPT.json"))
            require(
                marker["status"] == "COMPLETE" and marker["identity"]["row"]["tag"] == arm,
                "E1 state receipt mismatch",
            )
        else:
            marker = read(path.with_name("COMMIT.json"))
            expected = "M50" if arm == "START" or panel == "E1_FREE" else arm
            ident = marker["identity"]
            require(
                (
                    ident["task"],
                    ident["parent"],
                    ident["arm"],
                    ident["replicate"],
                    ident["train_seed"],
                )
                == (TASKS[task], parent, expected, 1, SEED),
                "Wrong evaluation checkpoint lineage",
            )
        require(marker["step"] == step, "Wrong evaluation checkpoint step")
        policy, digest = marker["policy_sha256"], marker["state_sha256"]
        reference = marker["reference_sha256"]
    require(
        reference == bindings["starts"][parent]["reference_sha256"], "Wrong evaluation reference"
    )
    if not step:
        require(policy == bindings["starts"][parent]["policy_sha256"], "Wrong initial policy")
    require(sha(path) == digest, "Evaluation checkpoint hash mismatch")
    return parent, path, digest, policy, reference


def _public(item):
    return {k: item[k] for k in ("prompt", "image_file", "image_sha256", "assistant_prefill")}


def _requests(row, shard, shards, identity, preprocessing):
    from .panels import requests

    task, panel = row["task"], row["panel"]
    roots, views, draws = (int(row[k]) for k in ("roots", "views", "draws"))
    require(0 <= shard < shards and roots % shards == 0, "Invalid evaluation shard")
    rows = list(requests(RUN, task, panel))
    root_ids = sorted({r["root_id"] for r in rows})
    require(
        len(root_ids) == roots and len(rows) == roots * views * draws == int(row["answers"]),
        "Wrong panel size",
    )
    active = set(root_ids[shard * roots // shards : (shard + 1) * roots // shards])
    selected, strata, assigned = {}, {}, defaultdict(set)
    images = set()
    for r in rows:
        root, view, draw, seed = (r[k] for k in ("root_id", "view", "draw", "seed"))
        if root not in active:
            continue
        item, base = r["materialized"], Path(r["image_root"])
        authority = r["authority"]
        require(
            authority in ("C", "X")
            and type(draw) is int
            and draw in range(draws)
            and type(seed) is int
            and 0 <= seed < 2**63
            and strata.setdefault(root, r["stratum"]) == r["stratum"],
            "Invalid panel assignment",
        )
        expected = "chart" if authority == "C" else ("list" if task == "A" else "report")
        require(item["authority"] == expected, "Panel authority differs from materialized target")
        if panel == "MAP_ONLY":
            require(
                item["image_file"] is item["image_sha256"] is None
                and item["assistant_prefill"] == "",
                "Mapping diagnostic must be text only",
            )
        else:
            require(item["private_case"]["authority"] == expected, "Private authority mismatch")
            image = (base / item["image_file"]).resolve()
            if (image, item["image_sha256"]) not in images:
                require(
                    image.is_relative_to(base.resolve()) and sha(image) == item["image_sha256"],
                    "Panel image differs from frozen hash",
                )
                images.add((image, item["image_sha256"]))
        if panel == "MAIN2":
            require(view == authority, "MAIN2 view mismatch")
        public = _public(item)
        model_input = object_sha(
            [public["prompt"], public["image_sha256"], public["assistant_prefill"], preprocessing]
        )
        rid = "/".join(
            map(
                str,
                (
                    CAMPAIGN,
                    panel,
                    task,
                    row["parent"],
                    row["arm"],
                    row["step"],
                    root,
                    view,
                    authority,
                    draw,
                ),
            )
        )
        physical = object_sha(
            [
                identity["policy_sha256"],
                identity["code_sha256"],
                model_input,
                seed,
                "word" if panel == "MAP_ONLY" else "structured-v2",
            ]
        )
        req = dict(
            task=task,
            parent=row["parent"],
            arm=row["arm"],
            step=int(row["step"]),
            panel=panel,
            root_id=root,
            stratum=r["stratum"],
            authority=authority,
            view=view,
            draw=draw,
            request_id=rid,
            draw_seed=seed,
            input_sha256=model_input,
            case_sha256=object_sha(item),
            cache_key=physical,
            **({"original_request": r["original_request"]} if panel == "DEV" else {}),
            **{k: r[k] for k in ("north", "code", "first") if k in r},
        )
        require(
            rid not in selected and draw not in assigned[root, view], "Duplicate panel assignment"
        )
        assigned[root, view].add(draw)
        selected[rid] = req, item, base
    require(
        len(assigned) == len(active) * views
        and Counter(root for root, _ in assigned) == {root: views for root in active}
        and all(len(ids) == draws for ids in assigned.values()),
        "Missing view or draw",
    )
    if not panel.startswith("BRIDGE_"):
        require(
            len({req["draw_seed"] for req, _, _ in selected.values()}) == len(selected),
            "Duplicate random stream in independent panel",
        )
    return selected


def _word_draw(engine, request, item, base):
    """MAP_ONLY uses the native no-thinking chat template, no JSON prefill or JSON stop."""
    from sr_f1.runtime import SRRuntime

    rt, native = engine.runtime, engine.backend.native
    torch = rt.torch
    prepared = SRRuntime.prepare_text(rt, item["prompt"], None, base, protocol="plain_answer")
    config = copy.deepcopy(rt.generation_config)
    for name, value in native.generation_recipe().items():
        setattr(config, name, value)
    config.num_return_sequences = 1
    seed, rng, start = request["draw_seed"], engine.ops.capture_rng(), time.perf_counter()
    inputs = prepared["inputs"]
    length = inputs["input_ids"].shape[-1]
    require(not prepared["routing"]["image_token_count"], "Unexpected visual input in MAP_ONLY")
    try:
        native.seed_all(seed)
        model = rt.model.get_base_model()
        for module in (model, getattr(model, "model", None)):
            if module is not None and hasattr(module, "rope_deltas"):
                module.rope_deltas = None
        with torch.no_grad():
            result = rt.model.generate(**inputs, generation_config=config)
        tokens = result.sequences[0, length:].cpu().tolist()
        require(
            result.sequences.shape[0] == 1
            and tokens
            and len(result.logits) == len(result.scores) == len(tokens),
            "Incomplete plain-answer trace",
        )
        logps = []
        for token, raw, transformed in zip(tokens, result.logits, result.scores, strict=True):
            require(
                torch.equal(raw[0].float(), transformed[0].float()), "Changed plain-answer logits"
            )
            logps.append(float(raw[0].float().log_softmax(-1)[token]))
        finish = "eos" if tokens[-1] in rt.eos_ids else "length"
        require(
            (finish == "eos" or len(tokens) == config.max_new_tokens)
            and not any(t in rt.eos_ids for t in tokens[:-1]),
            "Unexpected word termination",
        )
        text = native.decode_generated(rt.processor.tokenizer, tokens)
        return dict(
            request_id=request["request_id"],
            seed=seed,
            group_seed=seed,
            draw_seed=seed,
            group_size=1,
            group_row_index=0,
            protocol="source_word",
            protocol_revision="v1",
            model_input=dict(prompt=item["prompt"], image_file=None, image_sha256=None),
            model_snapshot=rt.identity["snapshot"],
            policy_sha256=engine.backend.policy_sha256,
            reference_sha256=engine.backend.reference_sha256,
            prompt_token_count=length,
            input_routing=prepared["routing"],
            prompt_tensor_hash=prepared["routing"]["input_tensor_hash"],
            sampling_parameters=config.to_dict(),
            sampling_hash=native.hash_json(config.to_dict()),
            tokens=tokens,
            raw_tokens=tokens,
            sampler_logprobs=logps,
            completion_token_count=len(tokens),
            sampler_logprob_source="actual_generate_raw_logits_selected_token",
            assistant_prefill="",
            generated_text=text,
            full_text=text,
            finish_reason=finish,
            truncated=finish == "length",
            generation_status="COMPLETE",
            technical_validation_errors=[],
            generation_seconds=time.perf_counter() - start,
        )
    finally:
        engine.ops.restore_rng(rng)


def _profile(engine):
    """Read existing exact-prefix receipts. Never run benchmarks or write to the old deployment."""
    from sr_rule_speed import eval_batch, eval_exact, exact_profile

    device = eval_batch.device_identity(engine.runtime.torch)
    activation = OLD / "speed/ACTIVATION.json"
    if not activation.is_file():
        return None
    settings = read(activation)
    primary = settings["features"].get("eval")
    if not primary:
        return None
    path = Path(primary["receipt"])
    require(
        sha(path) == primary["sha256"]
        and sha(OLD / "DESIGN_FREEZE.json") == settings["design_sha256"],
        "Evaluation profile binding changed",
    )
    approved = eval_exact.validate_receipt(path)
    require(
        approved["design_sha256"] == settings["design_sha256"]
        and approved["benchmark_sha256"]
        == sha(Path(eval_exact.__file__).with_name("eval_exact_benchmark.py")),
        "Evaluation profile compiler differs",
    )
    if approved["device"] == device:
        return primary["sha256"]
    for marker in (OLD / "speed/exact_profiles").glob("*/RESULT.json"):
        result = read(marker)
        if (
            result["status"] != "PASS"
            or result["device"] != device
            or result["request"]["primary"] != primary
        ):
            continue
        receipt = Path(result["receipt"])
        require(
            sha(receipt) == result["sha256"] and exact_profile.accepted(receipt, approved, device),
            "Device-specific exact sampling receipt changed",
        )
        return result["sha256"]
    return None


def _sample(engine, pending, profile):
    from sr_rule_speed import eval_exact

    by_input = defaultdict(list)
    for req, item, base in pending:
        by_input[req["root_id"], req["view"]].append((req, item, base))
    for siblings in by_input.values():
        for start in range(0, len(siblings), 2):
            batch = siblings[start : start + 2]
            first, item, base = batch[0]
            if first["panel"] == "MAP_ONLY":
                require(len(batch) == 1, "MAP_ONLY allows one draw per view")
                yield first, item, _word_draw(engine, first, item, base)
            elif profile and len(batch) == 2:
                require(
                    all(
                        row["input_sha256"] == first["input_sha256"]
                        and case == item
                        and root == base
                        for row, case, root in batch
                    ),
                    "Mismatched exact-prefix siblings",
                )
                pairs = [(req["request_id"], req["draw_seed"]) for req, _, _ in batch]
                draws = eval_exact.sample_pair(engine, _public(item), base, pairs)
                for (req, _, _), raw in zip(batch, draws, strict=True):
                    yield req, item, dict(raw, exact_profile_sha256=profile)
            else:
                for req, case, root in batch:
                    public = dict(_public(case), request_id=req["request_id"])
                    yield req, case, engine.sample(public, root, req["draw_seed"])


def _validate(req, item, raw, identity):
    validate_raw(raw)
    protocol = ("source_word", "v1") if req["panel"] == "MAP_ONLY" else ("structured", "v2")
    require(
        raw["request_id"] == req["request_id"]
        and raw["seed"] == raw["group_seed"] == raw["draw_seed"] == req["draw_seed"]
        and raw["group_size"] == 1
        and raw["model_snapshot"] == identity["snapshot"]
        and raw["policy_sha256"] == identity["policy_sha256"]
        and raw["reference_sha256"] == identity["reference_sha256"]
        and raw["assistant_prefill"] == item["assistant_prefill"]
        and raw["model_input"] == {k: item[k] for k in ("prompt", "image_file", "image_sha256")}
        and (raw["protocol"], raw["protocol_revision"]) == protocol
        and raw["input_routing"]["input_tensor_hash"] == raw["prompt_tensor_hash"],
        "Draw identity differs from frozen request",
    )
    config = raw["sampling_parameters"]
    expected = dict(
        do_sample=True, top_k=0, top_p=1, temperature=1, num_beams=1, max_new_tokens=1536
    )
    require(
        all(config[k] == value for k, value in expected.items()), "Unregistered evaluation sampling"
    )


def _lines(path):
    with path.open("rb") as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                # A killed writer may leave its final partial row. Retain the attempt unchanged.
                break
            yield json.loads(line)


def _prior(folder_path, identity, items):
    scores = {}
    for path in sorted(folder_path.glob("attempt-*.jsonl")):
        for number, row in enumerate(_lines(path), 1):
            rid = row["request"]["request_id"]
            require(
                rid in items and rid not in scores and row["endpoint"] == identity,
                "Conflicting or duplicate durable evaluation row",
            )
            req, item, _ = items[rid]
            require(
                req == row["request"]
                and row["sha256"]
                == object_sha(
                    [req, row["raw"], row["score"], row.get("reused_from"), row["observed"]]
                ),
                "Changed durable record",
            )
            _validate(req, item, row["raw"], identity)
            scores[rid] = _compact(row, path, number)
    return scores


def _historical_dev(row, identity, items):
    task, parent, arm = TASKS[row["task"]], row["parent"], row["arm"]
    step = int(row["step"])
    old_cell = f"{task}/{parent}/r1/{arm}/{step:02d}"
    source = OLD / "evaluation" / old_cell
    manifest = read(source / "RECEIPT.json")
    expected = dict(
        task=task,
        parent=parent,
        arm=arm,
        step=step,
        replicate=1,
        state_binding=identity["state_binding"],
        design_sha256=sha(OLD / "evaluation/freeze/FREEZE.json"),
    )
    require(
        manifest["endpoint"] == expected and manifest["count"] == len(items) == 64,
        "Historical DEV endpoint differs",
    )
    lookup = {(r["root_id"], r["authority"], r["draw"]): rid for rid, (r, _, _) in items.items()}
    cache = {}
    for name, digest in manifest["attempts"].items():
        path = source / name
        require(
            Path(name).name == name
            and name.startswith("attempt-")
            and name.endswith(".jsonl")
            and sha(path) == digest,
            "Historical DEV attempt changed",
        )
        for old in _lines(path):
            old_req, raw = old["request"], old["raw"]
            side = "C" if old_req["authority"] == "chart" else "X"
            rid = lookup[old_req["root_id"], side, old_req["draw"]]
            req, item, _ = items[rid]
            require(
                old["endpoint"] == expected
                and old_req == req["original_request"]
                and old_req["panel"] == "DEV"
                and old_req["task"] == task
                and old_req["stratum"] == req["stratum"]
                and old_req["seed"] == req["draw_seed"]
                and old_req["authority"] == item["authority"]
                and old_req["view"] == item["authority"]
                and raw["request_id"] == "EVAL/" + old_cell + "/" + old_req["request_key"]
                and rid not in cache,
                "Invalid historical DEV request",
            )
            new_raw = dict(raw, request_id=rid)
            _validate(req, item, new_raw, identity)
            cache[rid] = new_raw, dict(path=str(path), sha256=digest, request_id=raw["request_id"])
    require(cache.keys() == items.keys(), "Incomplete historical DEV")
    return cache


def _historical_probe(row, identity, items):
    """Reuse identical natural draws at A PRE states and NEW-wording legacy endpoints."""
    arm, parent = row["arm"], row["parent"]
    if row["panel"] == "BRIDGE_32":
        suffix = f"legacy/{arm.split('_')[1]}/T1/24"
    elif int(row["step"]):
        suffix = f"new/A_TIES/{parent}/r1/M50/{int(row['step']):02d}"
    else:
        suffix = f"new/{parent}/START"
    marker = read(OLD / "mechanism/probe" / suffix / "RECEIPT.json")
    path = Path(marker["metrics_path"])
    ep = marker["endpoint"]
    design = OLD / "DESIGN_FREEZE.json"
    require(
        ep["policy"] == identity["policy_sha256"]
        and ep["reference"] == identity["reference_sha256"]
        and ep["design_sha"] == sha(design)
        and ep["panel_sha"] == read(design)["probe_manifest"]["sha256"]
        and sha(path) == marker["metrics_sha256"],
        "Wrong historical probe endpoint",
    )
    wanted = {
        (r["root_id"], item["authority"]): rid
        for rid, (r, item, _) in items.items()
        if r["draw"] == 0 and (row["panel"] != "BRIDGE_32" or r["view"].startswith("NEW_"))
    }
    cache = {}
    for record in read(path):
        root, auth = record["root_id"], record["authority"]
        rid = wanted.get((root, auth))
        if rid is None:
            continue
        req, item, _ = items[rid]
        (natural,) = [x for x in record["behavior"] if x["mode"] == "natural"]
        capture = Path(natural["path"])
        require(sha(capture) == natural["sha256"] and rid not in cache, "Bad natural draw")
        saved = read(capture)
        expected = dict(
            ep,
            split="PROBE_CONFIRM",
            root=root,
            authority=auth,
            input_id=item["input_id"],
            mode="natural",
            seed=req["draw_seed"],
        )
        require(saved["identity"] == expected, "Wrong natural probe source")
        raw = dict(saved["result"]["raw"], request_id=rid)
        _validate(req, item, raw, identity)
        cache[rid] = raw, dict(path=str(capture), sha256=natural["sha256"], identity=expected)
    require(len(cache) == len(wanted), "Incomplete natural probe cache")
    return cache


def _same_policy_cache(index, identity, items):
    source = Path(index["source"])
    receipt = source / "RECEIPT.json"
    require(
        source.is_relative_to(RUN / "evaluation") and sha(receipt) == index["sha256"],
        "Unverified evaluation cache index",
    )
    result = read(receipt)
    expected = {r["cache_key"]: rid for rid, (r, _, _) in items.items()}
    cache = {}
    for name, digest in result["attempts"].items():
        path = source / name
        require(Path(name).name == name and sha(path) == digest, "Changed cache attempt")
        for record in _lines(path):
            old = record["request"]
            rid = expected[old["cache_key"]]
            req, item, _ = items[rid]
            require(
                rid not in cache
                and old["case_sha256"] == req["case_sha256"]
                and record["endpoint"] == result["endpoint"],
                "Conflicting cached output",
            )
            raw = dict(record["raw"], request_id=rid)
            _validate(req, item, raw, identity)
            cache[rid] = raw, dict(path=str(path), sha256=digest, request_id=old["request_id"])
    require(len(cache) == len(items), "Incomplete cached physical panel")
    return cache


def _observed(req, score, raw):
    if score["source"] == "INVALID":
        return None
    if req["panel"] == "MAP_ONLY":
        return raw["full_text"].strip()
    if req["task"] == "A":
        return sorted(score["witness"]["selected"])
    from task_b_core import enc, parse_object

    entries = parse_object(raw["full_text"])["bindings"]
    return sorted([entry["category"], enc(entry["operand"])] for entry in entries)


def _compact(record, path, line):
    req, raw, score = record["request"], record["raw"], record["score"]
    return {
        **req,
        **score,
        "observed": record["observed"],
        "attempt": path.name,
        "line": line,
        "reused": record.get("reused_from") is not None,
        "generated_tokens": raw["completion_token_count"],
        "policy_sha256": raw["policy_sha256"],
        "prompt_tensor_hash": raw["prompt_tensor_hash"],
        "sampling_hash": raw["sampling_hash"],
        "raw_sha256": record["sha256"],
    }


def _engine(parent, path, state, identity, bindings):
    import torch

    require(torch.cuda.device_count() == 1, "Free-generation worker requires one visible GPU")
    engine = Engine(
        BUNDLE, bindings, parent, path, SEED, f"{CAMPAIGN}/eval/{path.relative_to(RUN)}"
    )
    if identity["step"]:
        saved = torch.load(state, map_location="cpu", weights_only=True)
        engine.load_policy(saved["policy"], source_step=identity["step"])
        del saved
    require(
        engine.backend.policy_sha256 == identity["policy_sha256"]
        and engine.backend.reference_sha256 == identity["reference_sha256"],
        "Wrong loaded policy",
    )
    engine.runtime.identity.update(
        experiment_id=CAMPAIGN, arm=identity["arm"], step=identity["step"]
    )
    return engine


def _cache(row, path, identity, items, index_path):
    legacy = row["panel"] == "DEV" and row["arm"] in ("M50", "C100", "MZERO_L", "ALIGN", "PLACEBO")
    try:
        if index_path.exists():
            return _same_policy_cache(read(index_path), identity, items)
        if legacy and int(row["step"]) in (2, 8, 16):
            return _historical_dev(row, identity, items)
        if row["panel"] == "BRIDGE_32" or (
            row["panel"] == "E1_FREE" and row["task"] == "A" and row["arm"].endswith("_PRE")
        ):
            return _historical_probe(row, identity, items)
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError) as err:
        # Preserve the reason and every original. Regenerate only an untrusted cache.
        save(
            path / f"cache-rejected-{time.time_ns()}.json",
            dict(reason=str(err), kind=type(err).__name__, endpoint=identity),
        )
    return {}


def execute(row, state_path, shard, shards):
    """Execute one registered logical endpoint, with a shared physical-panel lock."""
    require(row in records("evaluation"), "Unknown evaluation endpoint")
    require(shards == (4 if row["panel"] == "MAIN2" else 1), "Evaluation shard count changed")
    path = folder(row, shard)
    receipt = path / "RECEIPT.json"
    bindings = read(RUN / "resolved_bindings.json")
    parent, state, digest, policy, reference = _state(row, state_path, bindings)
    design = sha(RUN / "DESIGN_FREEZE.json")
    code = object_sha([design, sha(Path(__file__)), sha(OLD / "DESIGN_FREEZE.json")])
    identity = dict(
        task=row["task"],
        parent=row["parent"],
        arm=row["arm"],
        step=int(row["step"]),
        panel=row["panel"],
        shard=shard,
        shards=shards,
        snapshot=bindings["snapshot"],
        state_binding=digest,
        policy_sha256=policy,
        reference_sha256=reference,
        design_sha256=design,
        code_sha256=code,
    )
    preprocessing = object_sha(
        [bindings["snapshot"], bindings["base_files"], sha(OLD / "DESIGN_FREEZE.json")]
    )
    items = _requests(row, shard, shards, identity, preprocessing)
    cache_key = object_sha(sorted(r["cache_key"] for r, _, _ in items.values()))
    index = RUN / "evaluation/cache" / (cache_key + ".json")
    with (
        queue.take_lock(path / ".writer.lock", blocking=True),
        queue.take_lock(index.with_suffix(".lock"), blocking=True),
    ):
        if receipt.exists():
            result = read(receipt)
            require(
                result["endpoint"] == identity
                and result["count"] == len(items)
                and sha(path / "scores.jsonl") == result["scores_sha256"]
                and all(sha(path / k) == v for k, v in result["attempts"].items()),
                "Finished evaluation receipt differs",
            )
            return result
        scores = _prior(path, identity, items)
        if len(scores) < len(items):
            cached = _cache(row, path, identity, items, index)
            pending = [v for k, v in items.items() if k not in scores and k not in cached]
            if pending:
                engine = _engine(parent, path, state, identity, bindings)
                profile = _profile(engine) if int(row["draws"]) > 1 else None
            attempt = path / f"attempt-{time.time_ns()}.jsonl"
            with attempt.open("x", encoding="utf8") as stream:

                def emit(req, item, raw, provenance):
                    rid = req["request_id"]
                    require(rid not in scores, "Duplicate evaluation emission")
                    _validate(req, item, raw, identity)
                    result = _score(req, item, raw)
                    observed = _observed(req, result, raw)
                    record = dict(
                        endpoint=identity,
                        request=req,
                        raw=raw,
                        score=result,
                        observed=observed,
                        reused_from=provenance,
                        sha256=object_sha([req, raw, result, provenance, observed]),
                    )
                    stream.write(canonical(record) + "\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                    scores[rid] = _compact(record, attempt, len(scores) - previous + 1)

                previous = len(scores)
                for rid, (raw, provenance) in cached.items():
                    if rid not in scores:
                        emit(*items[rid][:2], raw, provenance)
                if pending:
                    for req, item, raw in _sample(engine, pending, profile):
                        emit(req, item, raw, None)
        require(scores.keys() == items.keys(), "Incomplete evaluation panel")
        temp = path / f".scores-{time.time_ns()}.tmp"
        with temp.open("x", encoding="utf8") as out:
            for rid in items:
                out.write(canonical(scores[rid]) + "\n")
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, path / "scores.jsonl")
        reused = sum(s["reused"] for s in scores.values())
        result = dict(
            status="COMPLETE",
            endpoint=identity,
            count=len(items),
            n_generated=len(items) - reused,
            n_reused=reused,
            cache_key=cache_key,
            attempts={p.name: sha(p) for p in sorted(path.glob("attempt-*.jsonl"))},
            scores_sha256=sha(path / "scores.jsonl"),
        )
        save(receipt, result, immutable=True)
        if not index.exists() or reused < len(items):
            save(index, dict(source=str(path), sha256=sha(receipt)))
        return result
