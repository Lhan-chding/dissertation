"""SR-RULE-FEEDBACK E0 and E1. Frozen teacher-forced readouts and isolated M50 forks."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import itertools
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path
import tempfile

from sr_rule_mechanism.runtime import probe_cases as pc
from sr_rule_mechanism.runtime.training import load_json, object_sha, read_rows, sha
from sr_rule_mechanism.runtime.training_backend import Engine, require
from .common import RUN, OLD, BUNDLE, PLAN, TASKS, SEED, CAMPAIGN, records as _rows


ALT = {"A": "list", "B": "report"}
BRANCHES = ("TRUE", "C_OFF", "X_OFF", "BOTH_OFF", "ALL_ZERO", *(f"PX{i}" for i in range(8)))
STATE_KEYS = ("policy_sha256", "reference_sha256", "optimizer_sha256", "scheduler_sha256", "rng_sha256")
ROOT = RUN / "mechanism"


def _reference():
    path = PLAN / "tools/feedback.py"
    expected, = (line.split()[0] for line in (PLAN / "SHA256SUMS").read_text().splitlines()
                 if line.endswith("  tools/feedback.py"))
    require(sha(path) == expected, "Changed E1 permutation implementation")
    spec = importlib.util.spec_from_file_location("_registered_feedback", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def binding_candidates(task):
    """Same true evidence and selected subset for every vector and both authorities."""
    names = task["query"]["selected_categories"]
    k = task["query"]["k"]
    beta = dict(zip(task["world"]["categories"], task["world"]["series"]["Beta"], strict=True))
    report = task["report_beta"]
    require(len(names) == len(set(names)) == k and k in (2, 3) and all(beta[n] != report[n] for n in names),
            "B_bind requires unambiguous per-cell conflicts")
    facts = [dict(series=s, category=n, value=v[n]) for s, v in (("Beta", beta), ("ReportBeta", report))
             for n in names]
    # A newline separates the prefix from the opening bracket even under a BPE
    # tokenizer that merges adjacent punctuation. The comma closes the field.
    context = pc.compact(dict(evidence=facts, selected=names))[:-1] + ',"bindings":\n'
    candidates = []
    for pattern in itertools.product("CX", repeat=k):
        entries = [dict(category=n, operand=(beta if src == "C" else report)[n])
                   for n, src in zip(names, pattern, strict=True)]
        for order, bindings in (("forward", entries), ("reverse", entries[::-1])):
            candidates.append(dict(text=pc.compact(bindings) + ",", vector="".join(pattern), order=order))
    return dict(k=k, families=dict(bindings=dict(context=context, candidates=candidates)))


def binding_metrics(plan, scores):
    variants = defaultdict(dict)
    for item, score in zip(plan["families"]["bindings"]["candidates"], scores, strict=True):
        vector = variants[item["vector"]]
        require(item["order"] not in vector and score["token_count"] > 0 and math.isfinite(score["logprob"]),
                "Duplicate or invalid B_bind candidate")
        vector[item["order"]] = score
    k = plan["k"]
    require(set(variants) == {"".join(v) for v in itertools.product("CX", repeat=k)}
            and all(set(v) == {"forward", "reverse"} for v in variants.values()),
            "Incomplete B_bind vector or serialization")
    chart, report = "C" * k, "X" * k

    def aggregate(normalize):
        mass = {v: pc._lse([x["logprob"] / (x["token_count"] if normalize else 1)
                            for x in variants[v].values()]) for v in variants}
        total = pc._lse(list(mass.values()))
        mixed = pc._lse([m for v, m in mass.items() if v not in (chart, report)])
        return dict(margin=mass[chart] - mass[report], logmass=total, vector_logmass=mass,
                    mixed_logmass=mixed, q_mixed=math.exp(mixed - total),
                    q_chart=math.exp(mass[chart] - total), q_report=math.exp(mass[report] - total))

    return dict(bindings=aggregate(False), per_token=aggregate(True),
                lengths={v: {o: x["token_count"] for o, x in table.items()} for v, table in variants.items()})


def _check_panel(records, task, count):
    index = {}
    for r in records:
        key = r["structure"], r["root_id"], r["authority"]
        require(key not in index and r["authority"] in ("chart", ALT[task]), "Duplicate or invalid probe")
        require(sha(Path(r["public"]["image_file"])) == r["public"]["image_sha256"], "Probe image differs")
        index[key] = r
    roots = [(s, root) for s, root, a in index if a == "chart"]
    strata = Counter(s for s, _ in roots)
    require(len(index) == 2 * count and len({root for _, root in roots}) == len(roots) == count
            and len(strata) == 4 and set(strata.values()) == {count // 4}, "Wrong mechanism root allocation")
    for s, root in roots:
        c, x = (index[s, root, a] for a in ("chart", ALT[task]))
        require(c["plan"] == x["plan"] and c["public"]["image_sha256"] == x["public"]["image_sha256"]
                and c["public"]["prompt"] != x["public"]["prompt"]
                and c["free_rank"] == x["free_rank"], "Unmatched probe views")


def _path(task, parent):
    return OLD / "paths" / TASKS[task] / parent / "r1/M50"


def _freeze_file(path, data):
    if path.exists():
        require(load_json(path) == data, f"Changed frozen panel {path}")
    else:
        pc.save_json(path, data)
    return sha(path)


def freeze():
    """Bind the exact old A panel and M50 batches, and the new paired B candidate panel."""
    from . import panels

    design = load_json(OLD / "DESIGN_FREEZE.json")
    ref = design["probe_manifest"]
    path = OLD / ref["path"]
    require(sha(path) == ref["sha256"], "Changed legacy probe manifest")
    e0_a = [r for r in read_rows(path) if r["split"] == "PROBE_CONFIRM"]
    e1_a = [r for r in e0_a if r["free_rank"] < 8]
    e1_b = [dict(r, plan=binding_candidates(r["private_case"]["task"])) for r in panels.mechanism(RUN, "B")]
    manifest = dict(old_probe_sha256=ref["sha256"], feedback_sha256=sha(PLAN / "tools/feedback.py"),
                    panels={}, anchors={}, registry={})
    for tag, records in (("e0_A", e0_a), ("e1_A", e1_a), ("e1_B", e1_b)):
        _check_panel(records, tag[-1], 128 if tag == "e0_A" else 32)
        manifest["panels"][tag] = _freeze_file(ROOT / f"{tag}.json", records)
    e0_jobs, e1_jobs = _rows("e0"), _rows("e1")
    require(len({(r["parent"], r["arm"], r["step"]) for r in e0_jobs}) == len(e0_jobs) == 66
            and len({r["tag"] for r in e1_jobs}) == len(e1_jobs) == 168, "Incomplete E0/E1 registry")
    for kind in ("e0", "e1"):
        manifest["registry"][kind] = sha(PLAN / f"config/{kind}.csv")
    feedback = _reference()
    for row in e1_jobs:
        if row["branch"] != "PRE":
            continue
        task, parent, step = row["task"], row["parent"], int(row["pre"])
        anchor = row["tag"].removesuffix("_PRE")
        directory = _path(task, parent)
        pre = directory / f"step-{step:03d}/COMMIT.json"
        post = directory / f"step-{step+1:03d}/COMMIT.json"
        meta = load_json(post)
        require(meta["previous_commit_sha256"] == sha(pre) and meta["identity"]["arm"] == "M50"
                and meta["identity"]["train_seed"] == SEED, "Detached M50 anchor")
        require({r["branch"] for r in e1_jobs if r["tag"].startswith(anchor + "_")} == {"PRE", *BRANCHES},
                "Incomplete E1 branch allocation")
        groups = post.parent / "GROUPS.jsonl"
        require(sha(groups) == meta["artifact_sha256"][groups.name], "Changed M50 group schedule")
        transforms = {}
        for g in read_rows(groups):
            if g["authority"] == ALT[task] and g["planned_conflict"]:
                key = group_key(row, g["slot"])
                perms = [list(feedback.e1_permutation(key, i)) for i in range(8)]
                require(all(sorted(indices) == list(range(8)) for indices in zip(*perms, strict=True)),
                        "Unbalanced PX")
                transforms[key] = perms
        require(len(transforms) == 6, "Expected six X conflict groups")
        manifest["anchors"][anchor] = dict(pre=sha(pre), post=sha(post), permutations=transforms)
    require(len(manifest["anchors"]) == 12, "Missing E1 anchors")
    _freeze_file(ROOT / "manifest.json", manifest)
    return manifest


def group_key(row, slot):
    return f'{row["task"]}/{row["parent"]}/M50/pre{int(row["pre"]):02d}/batch{int(row["batch"]):02d}/slot{slot:02d}'


def transform(row, summaries, sources, feedback, permutations):
    """Apply one E1 intervention directly to the ordered production advantages."""
    branch, task = row["branch"], row["task"]
    require(branch in BRANCHES and len(summaries) == 16 and len(sources) == 128, "Invalid E1 allocation")
    masks, effective, groups = Counter(), [], []
    for slot, group in enumerate(summaries):
        require(group["slot"] == slot and group["authority"] in ("chart", ALT[task])
                and group["arm"] == "M50" and group["step"] == int(row["batch"])
                and group["parent"] == row["parent"] and group["task"] == TASKS[task],
                "Wrong E1 batch or G8 order")
        auth = "C" if group["authority"] == "chart" else "X"
        conflict = group["planned_conflict"]
        require(type(conflict) is bool, "Missing conflict flag")
        masks[auth, conflict] += 1
        keep = not (branch == "ALL_ZERO" or conflict and branch in ("BOTH_OFF", auth + "_OFF"))
        permute = conflict and auth == "X" and branch.startswith("PX")
        key = group_key(row, slot)
        params = dict(group_key=key, k=int(branch[-1])) if permute else {}
        source = sources[8*slot:8*slot+8] if conflict else None
        audit = feedback.audit_group(group["J"], group["c_strict"], source, auth,
                                     keep=keep, conflict=conflict, **params)
        raw = group["advantage_nominal"]
        require(raw == group["advantage_effective"] and len(raw) == 8, "M50 was already masked")
        perm = permutations[key][params["k"]] if permute else list(range(8))
        used = [raw[i] if keep else 0.0 for i in perm]
        require(all(abs(a-b) < 1e-6 for a, b in zip(used + raw, audit["A"] + audit["A_raw"], strict=True)),
                "M50 native advantage differs from CPU reference")
        effective.extend(used)
        groups.append(dict(audit, slot=slot, group_id=group["group_id"], J=group["J"], c=group["c_strict"],
                           source=source, permutation=perm, native_raw=raw, native_used=used, kl_keep=1))
    require(masks == {(a,d): (6 if d else 2) for a in "CX" for d in (True, False)}, "Wrong M50 margins")
    return effective, groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("freeze", "summarize"))
    if parser.parse_args().action == "summarize":
        from .mechanism_summary import summarize
        print(json.dumps(summarize()))
        return
    manifest = freeze()
    print(json.dumps(dict(anchors=len(manifest["anchors"]), panels=manifest["panels"])))



def _registry(kind, row):
    manifest = load_json(ROOT / "manifest.json")
    require(sha(PLAN / f"config/{kind}.csv") == manifest["registry"][kind] and row in _rows(kind),
            "Unregistered mechanism task")
    return manifest


def _anchor(row, manifest):
    task, parent = row["task"], row["parent"]
    anchor = f'{task}_{parent}_M50_pre{int(row["pre"]):02d}'
    spec = manifest["anchors"][anchor]
    directory = _path(task, parent)
    files = [directory / f"step-{int(row[field]):03d}/COMMIT.json" for field in ("pre", "batch")]
    require([sha(f) for f in files] == [spec["pre"], spec["post"]], "M50 anchor changed after freeze")
    return anchor, spec, load_json(files[0]), load_json(files[1])


def _compressed(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as stream:
        with gzip.GzipFile(filename="", fileobj=stream, mode="wb", compresslevel=2, mtime=0) as compressed:
            compressed.write(pc.compact(data).encode())
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, path)
    return sha(path)


def _check_state(state_path, marker, parent, step):
    import torch

    require(marker["step"] == step and sha(state_path) == marker["state_sha256"], "Wrong mechanism checkpoint")
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    require(state["step"] == step and state["parent"] == parent and state["train_seed"] == SEED
            and all(state[k] == marker[k] for k in STATE_KEYS), "Mechanism state identity mismatch")
    return state


def update(row, state_path):
    """Two-GPU POST. A new process loads the full, unmodified M50 pre-state for each fork."""
    from . import train, evaluate
    from sr_rule_mechanism.runtime.e1 import save_tensor

    manifest = _registry("e1", row)
    require(row["branch"] in BRANCHES, "PRE cannot update")
    anchor, spec, pre, post = _anchor(row, manifest)
    require(sha(PLAN / "tools/feedback.py") == manifest["feedback_sha256"], "E1 CPU reference changed")
    state_path = Path(state_path)
    saved = load_json(state_path.parent / "COMMIT.json")
    require(saved["identity"] == pre["identity"] and all(saved[k] == pre[k] for k in STATE_KEYS),
            "Foreign E1 optimizer or RNG")
    directory = ROOT / "e1" / row["tag"]
    receipt = directory / "RECEIPT.json"
    identity = dict(row=row, pre_commit_sha256=spec["pre"], post_commit_sha256=spec["post"],
                    raw_sha256=post["artifact_sha256"]["RAW.jsonl"], state_before_sha256=saved["state_sha256"],
                    design_sha256=sha(RUN / "DESIGN_FREEZE.json"))
    if receipt.exists():
        prior = load_json(receipt)
        require(prior["identity"] == identity and prior["status"] == "COMPLETE" and
                prior["state_sha256"] == sha(directory / "state.pt") and
                prior["traces_sha256"] == sha(directory / "traces.json.gz"), "Changed E1 receipt")
        return prior
    if row["branch"] != "TRUE":
        true = load_json(ROOT / "e1" / (anchor + "_TRUE") / "RECEIPT.json")
        require(true["status"] == "COMPLETE" and true["replay"] == "EXACT"
                and all(true["identity"][k] == identity[k] for k in identity if k != "row")
                and all(true[k] == post[k] for k in STATE_KEYS), "E1 fork requires an exact TRUE replay")

    state = _check_state(state_path, saved, row["parent"], int(row["pre"]))
    engine = train._engine(row["parent"], directory, f'{CAMPAIGN}/E1/{row["tag"]}')
    engine.load_state(state)
    del state
    old_path = _path(row["task"], row["parent"])
    train.verify_post(engine, old_path, int(row["pre"]))
    groups, rows, scores, summaries = train.batch(old_path, int(row["batch"]), BUNDLE)
    classified = [evaluate.classify(groups[i // 8]["private_case"], raw["full_text"], raw["finish_reason"], score)
                  for i, (raw, score) in enumerate(zip(rows, scores, strict=True))]
    require([c["target"] for c in classified] == [v for g in summaries for v in g["c_strict"]],
            "E1 target differs from committed M50 group")
    advantages, intervention = transform(row, summaries, [c["source"] for c in classified],
                                         _reference(), spec["permutations"])
    result = train.update(engine, rows, advantages)
    snapshot = engine.snapshot()
    require(snapshot["step"] == int(row["batch"]) and snapshot["reference_sha256"] == pre["reference_sha256"]
            and result["optimizer_calls"] == result["scheduler_calls"] == 1, "E1 update count or reference changed")
    replay = "INTERVENTION"
    if row["branch"] == "TRUE":
        train._verify(snapshot, post)
        replay = "EXACT"
    # POST is terminal. Keep inference tensors and full state digests; the frozen
    # M50 state, original batch and per-draw transform reproduce all optimizer state.
    checkpoint = {k: snapshot[k] for k in ("step", "parent", "train_seed", "run_id", "policy", *STATE_KEYS)}
    save_tensor(directory / "state.pt", checkpoint)
    traces_hash = _compressed(directory / "traces.json.gz", result.pop("traces"))
    changes = sum(g["n_changed"] for g in intervention)
    changes_x = sum(g["n_changed"] for g in intervention if g["authority"] == "X" and g["conflict"])
    record = dict(status="COMPLETE", identity=identity, step=snapshot["step"], replay=replay,
                  state_sha256=sha(directory / "state.pt"), traces_sha256=traces_hash,
                  pre_state={k: pre[k] for k in STATE_KEYS}, update=result, groups=intervention,
                  source="committed_M50", changed_rows=changes, changed_rate=changes / 128,
                  changed_rate_x_conflict=changes_x / 48,
                  informative_x_groups=sum(g["mixed_J"] for g in intervention if g["conflict"] and g["authority"] == "X"),
                  hardware=engine.backend.hardware, **{k: snapshot[k] for k in STATE_KEYS})
    pc.save_json(receipt, record)
    return record


def _probe_backend():
    """Read existing, device-specific acceptance receipts; never benchmark or write in OLD."""
    from sr_rule_speed import activation, probe_profile

    request = probe_profile.request_for(OLD)
    primary = probe_profile.checked(Path(request["primary"]["receipt"]), request["primary"]["sha256"])
    device = probe_profile.device()
    secondary = None
    if probe_profile.eligible(primary, device):
        key = hashlib.sha256(json.dumps([request, device], sort_keys=True).encode()).hexdigest()
        marker = OLD / "speed/probe_profiles" / key / "RESULT.json"
        if marker.exists():
            entry = load_json(marker)
            if entry["status"] == "PASS" and entry["device"] == device and entry["request"] == request:
                receipt = probe_profile.checked(Path(entry["receipt"]), entry["sha256"])
                require(probe_profile.passed(receipt, primary, device), "Invalid secondary device receipt")
                secondary = dict(primary_sha256=request["primary"]["sha256"], receipt_sha256=entry["sha256"])
    active = activation.activate("probe", OLD, load_json(OLD / "DESIGN_FREEZE.json"), secondary)
    return dict(cached=active, device=device,
                receipt_sha256=(secondary["receipt_sha256"] if secondary else request["primary"]["sha256"])
                if active else None)


def _score_view(backend, record, panel):
    plan, public = record["plan"], record["public"]
    results = {}
    for name, family in plan["families"].items():
        if panel == "e1_A" and name != "source":
            continue
        inputs = dict(public, assistant_prefill=family["context"])
        texts = [c["text"] for c in family["candidates"]]
        values = backend.candidates(inputs, texts)
        require(len(values) == len(texts) > 0, "Missing probe candidate")
        context = values[0]["context_token_ids"]
        if panel == "e1_B":
            expected = backend.prepare(inputs)["inputs"]["input_ids"][0].tolist()
            require(context == expected, "B_bind candidate merged across the common prefix")
        saved = []
        for value, text in zip(values, texts, strict=True):
            require(value["context_token_ids"] == context and value["merged_decoded"] == family["context"] + text
                    and value["token_count"] == len(value["tokens"]) == len(value["token_logprobs"])
                    and value["token_count"] > 0 and value["logprob"] == math.fsum(value["token_logprobs"]),
                    "Inconsistent candidate context, score or length")
            saved.append({k: v for k, v in value.items() if k not in ("context_token_ids", "merged_decoded")})
        results[name] = dict(context_token_ids=context, candidates=saved)
    payload = {name: family["candidates"] for name, family in results.items()}
    if panel == "e1_B":
        metrics = binding_metrics(plan, payload["bindings"])
        metrics["source_M"] = metrics["bindings"]["margin"]
    elif panel == "e0_A":
        metrics = pc.metrics(plan, payload)
        metrics["source_M"] = metrics["source"]["margin"]
    else:
        by_class = defaultdict(list)
        for cand, value in zip(plan["families"]["source"]["candidates"], payload["source"], strict=True):
            by_class[tuple(cand["induced"])].append(value["logprob"])
        masses = {labels: pc._lse(scores) for labels, scores in by_class.items()}
        metrics = dict(source_M=masses[tuple(plan["chart_selected"])] - masses[tuple(plan["list_selected"])],
                       classes=[dict(selected=key, logmass=value) for key, value in masses.items()])
    return dict(scores=results, metrics=metrics)


def _paired_metrics(rows, alternate):
    pairs = defaultdict(dict)
    for row in rows:
        key = (row["structure"], row["root_id"])
        require(row["authority"] not in pairs[key], "Duplicate probe authority")
        pairs[key][row["authority"]] = row
    paired = []
    for (structure, root), views in pairs.items():
        require(set(views) == {"chart", alternate}, "Unpaired mechanism root")
        for metric in ("source_M", "exec_M", "placebo_M", "per_token_M"):
            if metric not in views["chart"]:
                continue
            c, x = views["chart"][metric], views[alternate][metric]
            paired.append(dict(structure=structure, root_id=root, metric=metric, M_C=c, M_X=x, U=(c+x)/2, G=c-x))
    return paired
def _readout(row, state_path, marker, panel, tag, step, manifest):
    import fcntl

    task, parent = row["task"], row["parent"]
    folder = ROOT / panel[:2] / tag
    path = ROOT / f"{panel}.json"
    require(sha(path) == manifest["panels"][panel], "Changed frozen candidate panel")
    records = load_json(path)
    identity = dict(row=row, panel_sha256=manifest["panels"][panel], state_sha256=marker["state_sha256"],
                    policy_sha256=marker["policy_sha256"], reference_sha256=marker["reference_sha256"],
                    design_sha256=sha(RUN / "DESIGN_FREEZE.json"))
    receipt = folder / "PROBE.json"
    if receipt.exists():
        saved = load_json(receipt)
        require(saved["status"] == "COMPLETE" and saved["identity"] == identity
                and all(sha(Path(r["path"])) == r["sha256"] for r in saved["rows"]),
                "Mechanism readout changed")
        return saved

    state = _check_state(state_path, marker, parent, step)
    profile = _probe_backend()
    engine = Engine(BUNDLE, RUN / "resolved_bindings.json", parent, folder, SEED, f"{CAMPAIGN}/{panel}/{tag}")
    engine.runtime.identity.update(experiment_id=CAMPAIGN)
    require(engine.backend.reference_sha256 == marker["reference_sha256"], "Foreign probe reference")
    engine.load_policy(state["policy"], source_step=step)
    del state
    require(engine.backend.policy_sha256 == marker["policy_sha256"], "Foreign probe policy")
    # Identical POST policies can arise naturally for empty or uninformative
    # interventions. Share physical reads without changing the branch denominator.
    cache_key = object_sha({k: v for k, v in identity.items() if k not in ("state_sha256", "row")} |
                           dict(cached=profile["cached"], implementation=sha(Path(__file__))))
    cache = ROOT / "candidate_cache" / cache_key
    cache.mkdir(parents=True, exist_ok=True)
    rows = []
    num_calls = 0
    for i, record in enumerate(records):
        public = record["public"]
        require(sha(Path(public["image_file"])) == public["image_sha256"], "Input bytes changed after freeze")
        out = cache / f"{i:03d}.json.gz"
        key = object_sha((cache_key, i, record["plan"], public))
        with out.with_suffix(".lock").open("a+b") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if out.exists():
                with gzip.open(out, "rt") as stream:
                    scored = json.load(stream)
                require(scored["key"] == key and scored["digest"] == object_sha(scored["result"]),
                        "Mismatched cached candidate scores")
            else:
                result = _score_view(engine.backend, record, panel)
                scored = dict(key=key, result=result, profile=profile, digest=object_sha(result))
                _compressed(out, scored)
                num_calls += sum(len(v["candidates"]) for v in result["scores"].values())
        result = scored["result"]
        metrics = result["metrics"]
        entry = dict(root_id=record["root_id"], authority=record["authority"], structure=record["structure"],
                     free_rank=record["free_rank"], path=str(out), sha256=sha(out), candidate_sha256=object_sha(record["plan"]),
                     source_M=metrics["source_M"], candidates=sum(len(v["candidates"]) for v in result["scores"].values()))
        if panel == "e0_A":
            entry.update(exec_M=metrics["exec_M"], placebo_M=metrics["placebo_M"])
        elif panel == "e1_B":
            entry.update(per_token_M=metrics["per_token"]["margin"], q_mixed=metrics["bindings"]["q_mixed"],
                         mixed_logmass=metrics["bindings"]["mixed_logmass"])
        rows.append(entry)
    total = sum(r["candidates"] for r in rows)
    require(total == {"e0_A": 5504, "e1_A": 608, "e1_B": 768}[panel], "Incomplete candidate count")
    require(marker["policy_sha256"] == engine.backend.policy_sha256, "Teacher forcing changed the policy")
    result = dict(identity=identity, status="COMPLETE", profile=profile, candidates=total,
                  computed_this_attempt=num_calls, rows=rows, paired=_paired_metrics(rows, ALT[task]),
                  accounting=engine.backend.accounting)
    pc.save_json(receipt, result)
    return result


def e0(row, state_path):
    """Single-device A source and three-prefix execution probe."""
    manifest = _registry("e0", row)
    task, parent, arm, step = row["task"], row["parent"], row["arm"], int(row["step"])
    tag = f"{task}_{parent}_{arm}"
    path = Path(state_path)
    require(path.resolve() == (RUN / "paths" / tag / f"step-{step:03d}/state.pt").resolve(),
            "Unexpected E0 checkpoint path")
    marker = load_json(path.parent / "COMMIT.json")
    ident = marker["identity"]
    require((ident["task"], ident["parent"], ident["arm"], ident["train_seed"]) ==
            (TASKS[task], parent, arm, SEED), "Wrong E0 lineage")
    return _readout(row, path, marker, "e0_A", f"{tag}_{step:02d}", step, manifest)


def e1(row, state_path):
    """Single-device PRE/POST paired readouts. E1_FREE uses these exact same endpoints."""
    manifest = _registry("e1", row)
    _, spec, pre, _ = _anchor(row, manifest)
    path = Path(state_path)
    if row["branch"] == "PRE":
        marker = load_json(path.parent / "COMMIT.json")
        require(marker["identity"] == pre["identity"] and all(marker[k] == pre[k] for k in STATE_KEYS),
                "Wrong PRE lineage")
    else:
        require(path.resolve() == (ROOT / "e1" / row["tag"] / "state.pt").resolve(), "Wrong POST path")
        marker = load_json(path.parent / "RECEIPT.json")
        require(marker["status"] == "COMPLETE" and marker["identity"]["row"] == row and
                marker["identity"]["post_commit_sha256"] == spec["post"], "Wrong POST branch")
    step = int(row["pre"]) + int(row["updates"])
    return _readout(row, path, marker, "e1_" + row["task"], row["tag"], step, manifest)


if __name__ == "__main__":
    main()
