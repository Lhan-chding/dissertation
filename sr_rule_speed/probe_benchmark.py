"""Paired baseline/cache teacher forcing on fixed CALIB roots (no scientific outputs)."""
import argparse
import hashlib
import inspect
import json
import math
from pathlib import Path
from statistics import median
import time

from sr_rule_mechanism.runtime.backend import Backend
from sr_rule_mechanism.runtime.probe_cases import candidates, metrics, file_sha, save_json
from .probe import BASELINE, cached_candidates


def validate_rows(exact, fast):
    token_max = sum_max = 0.
    for a, b in zip(exact, fast, strict=True):
        for key in ("token_count", "tokens", "context_token_ids", "merged_decoded"):
            if a[key] != b[key]:
                raise ValueError(f"Different candidate {key}")
        for x, y in zip(a["token_logprobs"], b["token_logprobs"], strict=True):
            token_max = max(token_max, abs(x-y))
        if not math.isfinite(a["logprob"]) or not math.isfinite(b["logprob"]):
            raise ValueError("Nonfinite candidate sum")
        sum_max = max(sum_max, abs(a["logprob"] - b["logprob"]))
    return token_max, sum_max


def metric_error(exact, fast):
    if isinstance(exact, dict):
        if exact.keys() != fast.keys():
            raise ValueError("Different metric fields")
        return max((metric_error(v, fast[k]) for k,v in exact.items()), default=0.)
    if isinstance(exact, list):
        return max((metric_error(a,b) for a,b in zip(exact,fast,strict=True)), default=0.)
    if isinstance(exact, (int, float)):
        if not math.isfinite(fast):
            raise ValueError("Nonfinite candidate metric")
        return abs(exact-fast)
    if exact != fast:
        raise ValueError("Different metric labels")
    return 0.


def measure(engine, public, plan, repeats):
    import torch

    methods = {"baseline":BASELINE, "cached":cached_candidates}
    times = {name:[] for name in methods}
    records = {name:{} for name in methods}
    stats = []
    sync = torch.cuda.synchronize if torch.cuda.is_available() else lambda: None
    for view, family in plan["families"].items():
        inputs = dict(public, assistant_prefill=family["context"])
        texts = [cand["text"] for cand in family["candidates"]]
        local = {name:[] for name in methods}
        for iteration in range(repeats):
            for name in (("baseline","cached") if iteration%2==0 else ("cached","baseline")):
                # Both measurements include input projection with an empty prepared cache.
                engine._prepared_key = None
                sync()
                start = time.perf_counter()
                records[name][view] = methods[name](engine, inputs, texts)
                sync()
                local[name].append(time.perf_counter() - start)
            token, summed = validate_rows(records["baseline"][view], records["cached"][view])
            if iteration == 0:
                token_max, sum_max = token, summed
            token_max, sum_max = max(token_max,token), max(sum_max,summed)
        elapsed = {name:median(samples) for name,samples in local.items()}
        for name in times:
            times[name].append(elapsed[name])
        stats.append(dict(view=view, candidates=len(texts), seconds=elapsed,
                          token_max_abs=token_max, sequence_sum_max_abs=sum_max))
    error = metric_error(metrics(plan,records["baseline"]),metrics(plan,records["cached"]))
    return dict(families=stats, derived_metric_max_abs=error,
                seconds={name:sum(values) for name,values in times.items()})


def benchmark(args):
    from . import probe
    import torch

    freeze_bytes = (args.run/"DESIGN_FREEZE.json").read_bytes()
    freeze = json.loads(freeze_bytes)["probe_manifest"]
    manifest = args.run / freeze["path"]
    if file_sha(manifest) != freeze["sha256"]:
        raise ValueError("Probe manifest differs from design freeze")
    selected = {}
    with manifest.open() as stream:
        for line in stream:
            item = json.loads(line)
            if item["split"] == "CALIB" and item["authority"] == "chart":
                selected.setdefault(item["structure"], item)
            if len(selected)==4:
                break
    root = selected["2_choose_1"]
    broad = selected["4_choose_2"]
    # Benchmark production families on CALIB only, including extended serializations.
    panels = [(root,root["plan"],"small"),(broad,broad["plan"],"wide"),
              (broad,candidates(broad["private_case"],full=True),"serialization")]
    args.out.parent.mkdir(parents=True,exist_ok=True)
    engine = Backend(args.bundle,args.bindings,args.parent,args.out.parent)
    engine.runtime.identity["run_id"] = "technical-probe-benchmark"
    policy = engine.policy_sha256
    config = dict(token_max_abs=1e-3,sequence_sum_max_abs=1e-2,derived_metric_max_abs=1e-2,
                  minimum_speedup=1.05)
    speed_sha=file_sha(Path(probe.__file__))
    report = dict(status="FALLBACK",profile="baseline", eligible=False, method="shared_prefix_hybrid_cache",
                  design_sha256=hashlib.sha256(freeze_bytes).hexdigest(),
                  source_sha256=speed_sha, benchmark_sha256=file_sha(Path(__file__)),
                  timings={}, speedup=None,
                  policy_sha256=policy, probe_speed_sha256=speed_sha,
                  baseline_sha256=file_sha(Path(inspect.getfile(BASELINE))),
                  torch_version=torch.__version__, hardware=engine.hardware, bounds=config,
                  repeats=args.repeats, panels=[])
    try:
        # Exclude one-time CUDA and library startup from paired timers.
        fam=root["plan"]["families"]["chart"]
        public=dict(root["public"],assistant_prefill=fam["context"])
        texts=[cand["text"] for cand in fam["candidates"][:2]]
        for fn in (BASELINE,cached_candidates):
            fn(engine, public, texts)
        for item,plan,label in panels:
            res=measure(engine,item["public"],plan,args.repeats)
            report["panels"].append(dict(root_id=item["root_id"],family_set=label,**res))
        checks=report["panels"]
        families=[v for panel in checks for v in panel["families"]]
        report.update(token_max_abs=max(r["token_max_abs"] for r in families),
                      sequence_sum_max_abs=max(r["sequence_sum_max_abs"] for r in families),
                      derived_metric_max_abs=max(r["derived_metric_max_abs"] for r in checks))
        report["timings"]={key:sum(r["seconds"][key] for r in checks) for key in ("baseline","cached")}
        report["speedup"]=report["timings"]["baseline"]/report["timings"]["cached"]
        if engine.policy_sha256 != policy:
            raise ValueError("Inference mutated backend parameters")
        if (all(report[key]<=config[key] for key in ("token_max_abs","sequence_sum_max_abs","derived_metric_max_abs"))
                and report["speedup"]>=config["minimum_speedup"]):
            report.update(status="PASS",profile="cached",eligible=True)
    except (RuntimeError,ValueError,TypeError) as exc:
        report["error"] = repr(exc)
    save_json(args.out,report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("bundle","bindings","run","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--parent",choices=("b0","b1"),default="b0")
    parser.add_argument("--repeats",type=int,default=2)
    args=parser.parse_args()
    if not args.out.is_absolute() or args.out.suffix.lower()!=".json":
        parser.error("--out must be an absolute JSON file path")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    print(json.dumps(benchmark(args),ensure_ascii=False,allow_nan=False))


if __name__ == "__main__":
    main()
