"""E0/E1 jobs for the shared queue. Each branch starts a separate native trainer."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import sys
from pathlib import Path

from . import e1
from .probe_cases import compact, file_sha, metrics, save_json, seed
from .queue import write_json


def _formal(run, parent, rep, arm, step):
    root = run / "paths/A_TIES" / parent / f"r{rep}" / arm / f"step-{step:03d}"
    return dict(kind="commit", receipt=str(root/"COMMIT.json"), state_path=str(root/"state.pt"))


def _historical(bindings):
    # Only independently recovered historical endpoints enter the supplementary panel.
    return {k:v for k,v in bindings.get("legacy_states", {}).items() if v.get("state_path")}


def queue_entries(bundle, run, bindings):
    bundle, run, bindings_path = (Path(p).resolve() for p in (bundle, run, bindings))
    records = json.loads(bindings_path.read_text())
    matrix = json.loads((bundle / "config/run_matrix.json").read_text())
    historical = _historical(records)
    mode = records["e1_anchor_mode"]
    entries = []

    def add(job, op, deps, **spec):
        out = run/"mechanism"/job
        path = run/"queue/specs/mechanism"/(job + ".json")
        write_json(path, dict(spec, job=job, op=op, bundle=str(bundle), run=str(run),
                              bindings=str(bindings_path), directory=str(out)), freeze=True)
        receipt = str(out/"RECEIPT.json")
        entries.append(dict(id=job, deps=list(dict.fromkeys(deps)),
                            gpus=1 if op == "probe" else 2,
                            argv=[sys.executable, "-m", "sr_rule_mechanism.runtime.probes",
                                  "--job-json", str(path)], receipt=receipt))
        return receipt

    def measure(job, deps, parent, state, *, calib=False, sensitivity=False, e1_only=False):
        add(job, "probe", deps, parent=parent, state=state, calib=calib,
            sensitivity=sensitivity, e1_only=e1_only)

    for parent in ("b0","b1"):
        measure("probe/new/"+parent+"/START", [], parent, dict(kind="genesis"),
                calib=True, sensitivity=True)
    for row in matrix:
        if row["task"] != "A_TIES":
            continue
        parent, rep, arm = row["parent"], row["replicate"], row["arm"]
        for step in (2,8,16,24):
            cell = f"A_TIES/{parent}/r{rep}/{arm}/{step:02d}"
            measure("probe/new/"+cell, ["train/"+cell], parent,
                    _formal(run,parent,rep,arm,step), sensitivity=step==24)
    for key, state in historical.items():
        _, arm, step = key.split("/")
        if (arm=="START" and step=="00") or (arm in ("T0","T1") and step in ("08","16","24")):
            measure("probe/legacy/"+key, [], "b0", dict(state,kind="legacy"), sensitivity=step in ("00","24"))

    anchors = []
    if mode == "HISTORICAL_SATDOSE":
        for hist_seed in (11031,11032):
            for arm, step in (("START",0),("T0",8),("T1",8)):
                tag = f"{hist_seed}/{arm}/{step:02d}"
                anchors.append((dict(id=tag, mode=mode, seed=hist_seed, parent="b0", arm=arm, step=step),
                                dict(historical[tag],kind="legacy"),[]))
    elif mode == "NEW_CAMPAIGN":
        for parent in ("b0","b1"):
            for arm, step in (("START",0),("ALIGN",8),("C100",8)):
                path_arm = "ALIGN" if not step else arm
                tag = f"{parent}/{arm}/{step:02d}"
                dep = f"train/A_TIES/{parent}/r1/{path_arm}/{max(2,step):02d}"
                anchors.append((dict(id=tag,mode=mode,seed=2026120711,parent=parent,arm=arm,step=step),
                                _formal(run,parent,1,path_arm,step),[dep]))
    else:
        raise ValueError("Missing frozen E1 cohort choice")
    for anchor, state, deps in anchors:
        parent, tag = anchor["parent"], anchor["id"]
        for exposure in (0,75):
            batch_id = f"e1/batch/{tag}/{exposure}"
            batch_deps = list(deps)
            if mode == "NEW_CAMPAIGN" and anchor["step"] == 0:
                arm = "ALIGN" if exposure==0 else "C100"
                batch_deps.append(f"train/A_TIES/{parent}/r1/{arm}/02")
            batch = add(batch_id,"batch",batch_deps,parent=parent,anchor=anchor,state=state,exposure=exposure)
            for branch in e1.BRANCHES:
                job = f"e1/update/{tag}/{exposure}/{branch}"
                receipt = add(job,"update",[batch_id],parent=parent,anchor=anchor,state=state,exposure=exposure,
                              branch=branch,batch_receipt=batch)
                measure(f"probe/post/{tag}/{exposure}/{branch}",[job],parent,
                        dict(kind="e1",receipt=receipt),sensitivity=anchor["step"]==0,e1_only=True)
    return entries


def _load(engine, spec):
    import torch

    state, op = spec["state"], spec["op"]
    kind = state["kind"]
    if kind == "genesis":
        return
    if kind == "legacy":
        meta = state
        filename, expected = Path(meta["state_path"]), meta["file_sha256"]
    else:
        meta = json.loads(Path(state["receipt"]).read_text())
        filename = Path(meta["state_path"] if kind=="e1" else state["state_path"])
        expected = meta["file_sha256" if kind=="e1" else "state_sha256"]
    if file_sha(filename) != expected:
        raise ValueError("Mechanism checkpoint differs from its binding")
    payload = torch.load(filename, map_location="cpu", weights_only=True)
    if (engine.ops.state_hash(payload["policy"]) != meta["policy_sha256"]
            or payload["reference_sha256"] != meta["reference_sha256"]
            or payload["reference_sha256"] != engine.backend.reference_sha256):
        raise ValueError("Mechanism policy/reference identity differs")
    fresh_historical = kind=="legacy" and spec.get("anchor",{}).get("step")==0
    # An old R24 provides weights for a fresh START. Already-created SATDOSE
    # step-zero checkpoints additionally carry the exact fresh RNG/Adam context.
    if op=="probe" or (fresh_historical and payload["step"] != 0):
        is_r24 = kind=="legacy" and (
            spec.get("anchor",{}).get("step")==0 or "/START/00" in spec["job"])
        engine.load_policy(payload["policy"], source_step=0 if is_r24 else payload["step"])
    else:
        if kind=="legacy":
            for key in ("optimizer","scheduler","rng"):
                if meta.get(key+"_sha256"):
                    payload[key+"_sha256"] = meta[key+"_sha256"]
            bound_order = payload["identity"]["optimizer_parameter_order"]
            actual_groups = engine.optimizer.param_groups
            names_by_object = {id(p):name for name,p in engine.parameters.items()}
            if len(bound_order) != len(actual_groups):
                raise ValueError("Historical Adam parameter-group count differs")
            for entries, actual, serialized in zip(bound_order,actual_groups,payload["optimizer"]["param_groups"],strict=True):
                names = [names_by_object[id(p)] for p in actual["params"]]
                if ([p["name"] for p in entries] != names or
                        [p["parameter_id"] for p in entries] != serialized["params"]):
                    raise ValueError("Historical optimizer parameter order differs")
        engine.load_state(payload)
        if payload.get("rng_sha256") and engine.ops.state_hash(engine.ops.capture_rng()) != payload["rng_sha256"]:
            raise ValueError("Restored original RNG differs from the bound pre-state")
    if fresh_historical and op in ("batch","update"):
        cohort = json.loads(Path(spec["bindings"]).read_text())["legacy_states"]
        source = cohort[f'{spec["anchor"]["seed"]}/T0/08']
        # The resolver pins the entire donor checkpoint; mmap faults only RNG
        # tensor pages here. Its RNG digest also occurs in all four GENESIS receipts.
        packed = torch.load(source["state_path"],map_location="cpu",weights_only=True,mmap=True)["rng"]
        engine.restore_historical_start_rng(packed,source["rng_sha256"])
    if op != "probe" and engine.step != spec["anchor"]["step"]:
        raise ValueError("E1 anchor optimizer cursor differs")


def _cache(path, identity, compute):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix(".lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            stored = json.loads(path.read_text())
            if stored["identity"] != identity:
                raise ValueError("Probe cache identity conflict")
            return stored["result"]
        result = compute()
        save_json(path,dict(identity=identity,result=result))
        return result


def _probe(engine, spec, bundle, run, bindings, directory):
    from .scorer import score_response

    freeze = json.loads((run/"DESIGN_FREEZE.json").read_text())
    ref = freeze["probe_manifest"]
    manifest = run / ref["path"]
    if file_sha(manifest) != ref["sha256"]:
        raise ValueError("Probe panel differs from DESIGN_FREEZE")
    policy, reference = engine.backend.policy_sha256, engine.backend.reference_sha256
    code = {name:file_sha(Path(__file__).with_name(name+".py")) for name in
            ("backend","probe_cases","probes","scorer")}
    endpoint = dict(policy=policy,reference=reference, panel_sha=ref["sha256"],
                    design_sha=file_sha(run/"DESIGN_FREEZE.json"), code=code)
    common = hashlib.sha256(compact(endpoint).encode()).hexdigest()
    cache = run/"probe_cache"/common
    index = []
    totals = {"candidates":0,"generations":0}
    for record in e1.read_rows(manifest):
        split, root, authority = (record[k] for k in ("split","root_id","authority"))
        if split=="CALIB" and not spec["calib"] or split=="PROBE_SERIALIZATION" and not spec["sensitivity"]:
            continue
        plan,public = record["plan"],record["public"]
        identity = dict(endpoint, split=split,root=root,authority=authority,input_id=record["input_id"])
        base = cache/split/root/authority
        def score():
            scores = {}
            for view, family in plan["families"].items():
                inputs = dict(public,assistant_prefill=family["context"])
                results = engine.backend.candidates(inputs,[cand["text"] for cand in family["candidates"]])
                if len(results) != len(family["candidates"]):
                    raise ValueError("Probe candidate family incomplete")
                # Context is shared across all candidates in this family, store once.
                context = results[0]["context_token_ids"]
                for item in results:
                    if item.pop("context_token_ids") != context or item["token_count"] != len(item["tokens"]):
                        raise ValueError("Candidate tokens do not share the recorded boundary")
                scores[view] = dict(context_token_ids=context, candidates=results)
            items = {v:obj["candidates"] for v,obj in scores.items()}
            result = dict(scores=scores,metrics=metrics(plan,items))
            if split=="PROBE_SERIALIZATION":
                result["metrics_two_orders"] = metrics(plan,items,primary_only=True)
            return result
        score_file = base/"candidates.json"
        result = _cache(score_file,identity,score)
        totals["candidates"] += sum(len(f["candidates"]) for f in result["scores"].values())
        free = []
        modes = []
        if split=="CALIB" or (split=="PROBE_CONFIRM" and record["free_rank"] < (4 if spec["e1_only"] else 8)):
            modes = ["natural"] if spec["e1_only"] else ["natural","forced_chart","forced_list"]
        for mode in modes:
            draw_split = "PROBE_FREE" if split == "PROBE_CONFIRM" else split
            s = seed("A_TIES",draw_split,root,authority,mode,0)
            inp = dict(public,assistant_prefill="{" if mode=="natural" else plan["families"][mode[7:]]["context"])
            def generate():
                raw, = engine.backend.generate(inp,s,[s])
                if raw["generation_status"] != "COMPLETE" or raw["technical_validation_errors"]:
                    raise ValueError("Incomplete free-behavior generation")
                scores = score_response(raw["full_text"],record["private_case"],raw["finish_reason"],bundle=bundle)
                return dict(raw=raw,score=scores)
            free_path = base/(mode+".json")
            _cache(free_path, dict(identity, mode=mode,seed=s),generate)
            free.append(dict(mode=mode,path=str(free_path),sha256=file_sha(free_path)))
            totals["generations"] += 1
        index.append(dict(split=split,root_id=root,authority=authority,structure=record["structure"],
                          candidate_path=str(score_file),candidate_sha256=file_sha(score_file),behavior=free,
                          metrics=result["metrics"],metrics_two_orders=result.get("metrics_two_orders")))
    path = directory/"probe_metrics.json"
    save_json(path,index)
    if engine.backend.policy_sha256 != policy:
        raise ValueError("Inference changed the policy")
    return dict(endpoint=endpoint, metrics_path=str(path), metrics_sha256=file_sha(path), **totals,
                backend_accounting=engine.backend.accounting)


def execute(path):
    from .training_backend import Engine

    spec = json.loads(Path(path).read_text())
    bundle, run, directory, bp = map(Path, (spec["bundle"],spec["run"],spec["directory"],spec["bindings"]))
    if path.resolve() != (run/"queue/specs/mechanism"/(spec["job"]+".json")).resolve():
        raise ValueError("Wrong mechanism queue entry")
    directory.mkdir(parents=True,exist_ok=True)
    out = directory/"RECEIPT.json"
    if out.exists():
        receipt = json.loads(out.read_text())
        if receipt.get("spec_sha256") != file_sha(path):
            raise ValueError("Existing receipt refers to another job specification")
        if spec["op"] == "batch":
            e1.retire_batch_group_cache(directory,receipt)
        return
    cfg = json.loads(bp.read_text())
    engine = Engine(bundle,cfg,spec["parent"],directory,spec.get("anchor",{}).get("seed",0),spec["job"])
    _load(engine,spec)
    if spec["op"]=="probe":
        result = _probe(engine,spec,bundle,run,cfg,directory)
    elif spec["op"]=="batch":
        result = e1.collect_batch(engine,spec,bundle,run,cfg,directory)
    elif spec["op"]=="update":
        result = e1.one_update(engine,spec,directory)
    else:
        raise ValueError("Unregistered mechanism operation")
    receipt = dict(result,status="COMPLETE",job=spec["job"],spec_sha256=file_sha(path))
    save_json(out,receipt)
    if spec["op"] == "batch":
        e1.retire_batch_group_cache(directory,receipt)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-json",type=Path,required=True)
    execute(parser.parse_args().job_json)
