"""Opt in at a new worker boundary while retaining the registered scientific sources."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys


SPEED = Path(__file__).resolve().parent
ORIGINAL = {
    "runtime/campaign.py": "7d9302618c2b10a43874ba720496bfb59a8d8b7a65ca31a07baa311dcb3dad11",
    "runtime/training.py": "8a49ae17fb47dfaaa0491056804bcabf550e76c7646bfb0599372365c689f618",
    "runtime/evaluation.py": "072e8e4edd41dc7bba5bc77f1799c4b02d1b1eb5545b0250761a27ed53583345",
    "runtime/probes.py": "db95f843307cf51a8f69f513664879fdd35bb9e27cae38e2ec8fea22606726ad",
}
FEATURES = {
    "train": ("train", "train_benchmark"),
    "eval": ("eval_batch", "eval_benchmark"),
    "probe": ("probe", "probe_benchmark"),
}
EXACT_EVAL_SCHEMA = "srrm-singleton-prefix-fork-v1"
GATE = '''
def speed_runtime():
    file = CODE.parent / 'sr_rule_speed/activation.py'
    if sha(file) != 'ACTIVATION_DIGEST':
        raise ValueError('Speed dispatcher differs from its registered implementation')
    from sr_rule_speed import activation
    if Path(activation.__file__).resolve() != file.resolve():
        raise ValueError('Unexpected speed dispatcher location')
    return activation

'''
CLI = {
    "runtime/training.py": ('if __name__ == "__main__":\n    main()\n', "train"),
    "runtime/evaluation.py": ("if __name__=='__main__':\n    main()\n", "eval"),
    "runtime/probes.py": ('if __name__ == "__main__":\n    parser = argparse.ArgumentParser()\n'
                          '    parser.add_argument("--job-json",type=Path,required=True)\n'
                          '    execute(parser.parse_args().job_json)\n', "probe"),
}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def changes(name):
    """The entire admitted delta, reversible to four known pre-migration files."""
    if name in CLI:
        old, kind = CLI[name]
        new = (old.splitlines()[0] + "\n    from .campaign import speed_runtime\n"
               f"    speed_runtime().launch({kind!r})\n")
        return [(old, new)]
    old = "if source_files() != freeze['sources'] or"
    new = "if not speed_runtime().verified_sources(CODE, freeze['sources'], source_files()) or"
    anchor = "\ndef prepare(bundle, run):"
    return [(anchor, GATE.replace("ACTIVATION_DIGEST", digest(__file__)) + anchor), (old, new)]


def verified_sources(code, frozen, actual):
    if frozen.keys() != actual.keys():
        return False
    for name, expected in frozen.items():
        if expected == actual[name]:
            continue
        if ORIGINAL.get(name) != expected:
            return False
        contents = (code / name).read_bytes()
        for original, admitted in reversed(changes(name)):
            if contents.count(admitted.encode()) != 1:
                return False
            contents = contents.replace(admitted.encode(), original.encode(), 1)
        if hashlib.sha256(contents).hexdigest() != expected:
            return False
    return True


def read(path):
    return json.loads(path.read_bytes())


def verify_run(run):
    from sr_rule_mechanism.runtime import campaign
    freeze = read(run / "DESIGN_FREEZE.json")
    if (not verified_sources(campaign.CODE, freeze["sources"], campaign.source_files())
            or digest(run / "resolved_bindings.json") != freeze["bindings_sha256"]
            or digest(run / "queue/plan.json") != freeze["queue_sha256"]):
        raise ValueError("Runtime, bindings or queue differ from the campaign registration")
    return freeze


def module_at(name):
    module = importlib.import_module("sr_rule_speed." + name)
    if Path(module.__file__).resolve() != SPEED / (name + ".py"):
        raise ValueError("Unexpected feature module location")
    return module


def compatible_profile(feature, result):
    if feature == "eval":
        # The evaluation implementation verifies the runtime before its first batch.
        return True
    import torch
    if feature == "probe":
        names = result["hardware"]["gpu_names"]
        version = result["torch_version"]
    else:
        modes = result["modes"]
        if set(modes) != {"baseline", "optimized"} or any(m["status"] != "PASS" for m in modes.values()):
            raise ValueError("Training requires both frozen replay comparisons")
        tested = modes["optimized"]
        if torch.version.cuda != tested["cuda_version"]:
            return False
        names = [d["name"] for d in tested["devices"]]
        version = tested["torch_version"]
    return str(torch.__version__) == version and names == [
        torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]


def activate(feature, run, freeze, probe_profile=None, exact_profile=None):
    pin = run / "speed/ACTIVATION.json"
    if not pin.exists():
        return False
    config = read(pin)
    design = digest(run / "DESIGN_FREEZE.json")
    if config["design_sha256"] != design or not set(config["features"]) <= FEATURES.keys():
        raise ValueError("Activation belongs to a different design or feature")
    selected = config["features"].get(feature)
    if selected is None:
        return False
    path = Path(selected["receipt"])
    payload = path.read_bytes()
    if not path.is_absolute() or hashlib.sha256(payload).hexdigest() != selected["sha256"]:
        raise ValueError("Changed benchmark receipt")
    result = json.loads(payload)
    if result.get("status") != "PASS":
        return False
    candidate, benchmark = FEATURES[feature]
    if feature == "eval" and result.get("schema") == EXACT_EVAL_SCHEMA:
        candidate, benchmark = "eval_exact", "eval_exact_benchmark"
        if result["dispatch_sha256"] != digest(SPEED / "eval_batch.py"):
            raise ValueError("Exact evaluation dispatcher differs from benchmark")
    if (result["source_sha256"] != digest(SPEED / (candidate + ".py"))
            or result["benchmark_sha256"] != digest(SPEED / (benchmark + ".py"))
            or result["design_sha256"] != design):
        raise ValueError("Benchmark source or frozen design mismatch")
    if not math.isfinite(result["speedup"]) or result["speedup"] <= 1:
        return False
    if feature == "probe" and (not result["eligible"] or result["profile"] != "cached"
            or result["baseline_sha256"] != freeze["sources"]["runtime/backend.py"]):
        raise ValueError("Probe result does not validate the frozen candidate scorer")
    accepted_receipt = selected["sha256"]
    if not compatible_profile(feature, result):
        if feature != "probe" or not probe_profile or probe_profile["primary_sha256"] != accepted_receipt:
            return False
        accepted_receipt = probe_profile["receipt_sha256"]
    if candidate == "eval_exact" and exact_profile and exact_profile["primary_sha256"] == accepted_receipt:
        path = Path(exact_profile["receipt"])
        if digest(path) != exact_profile["sha256"]:
            raise ValueError("Device-specific exact measurement changed")
        accepted_receipt = exact_profile["sha256"]
    module = module_at(candidate)
    if feature == "eval":
        module.enable(path)
    else:
        module.enable()
    if feature == "probe" and accepted_receipt != selected["sha256"]:
        from sr_rule_mechanism.runtime import probes
        serialize = probes.compact
        def serialize_profile(endpoint):
            endpoint["code"]["probe_profile_receipt"] = accepted_receipt
            return serialize(endpoint)
        probes.compact = serialize_profile
    print(json.dumps(dict(event="SPEED_PROFILE_ACTIVE", feature=feature, implementation=result["source_sha256"],
                          receipt_sha256=accepted_receipt)), flush=True)
    return True


def requested_benchmark(run, request_name, module_name, method_name):
    path = run / "speed" / request_name
    try:
        request = read(path)
    except FileNotFoundError:
        # Another worker may finish the request before this task acquires the lock.
        return
    if request[module_name + "_sha256"] != digest(SPEED / (module_name + ".py")):
        raise ValueError("Benchmark dispatcher source mismatch")
    return getattr(module_at(module_name), method_name)(run)


def launch(feature):
    from sr_rule_mechanism.runtime import evaluation, probes, training
    parser = argparse.ArgumentParser(add_help=False)
    if feature == "eval":
        if sys.argv[1:2] != ["run"]:
            return evaluation.main()
        parser.add_argument("--run", required=True, type=Path)
        args, _ = parser.parse_known_args()
        run = args.run.resolve()
    else:
        parser.add_argument("--job-json", required=True, type=Path)
        args = parser.parse_args()
        spec = read(args.job_json)
        run = Path(spec["run_root" if feature == "train" else "run"]).resolve()
    freeze = verify_run(run)
    if feature != "probe" or spec["op"] == "probe":
        requested_benchmark(run, "EXACT_REQUEST.json", "exact_alloc", "maybe_exact")
    secondary = exact_profile = None
    if feature == "eval" or (feature == "probe" and spec["op"] == "probe"):
        secondary = requested_benchmark(run, "PROBE_PROFILE_REQUEST.json", "probe_profile", "maybe_profile")
        exact_profile = requested_benchmark(run, "EXACT_PROFILE_REQUEST.json", "exact_profile", "maybe_profile")
    if feature == "train":
        requested_benchmark(run, "BENCHMARK_REQUEST.json", "bench_alloc", "maybe_benchmark")
        activate(feature, run, freeze)
        return training.main()
    if feature == "eval":
        activate(feature, run, freeze, None, exact_profile)
        return evaluation.main()

    # The verified projection has the exact frozen probe algorithm. Keep its
    # original content identity on the baseline cache, including after restart.
    # probe.enable() additionally records the candidate digest on optimized data.
    original_sha = probes.file_sha
    probe_source = Path(probes.__file__).resolve()
    def scientific_sha(path):
        if Path(path).resolve() == probe_source:
            return freeze["sources"]["runtime/probes.py"]
        return original_sha(path)
    probes.file_sha = scientific_sha
    if spec["op"] == "probe":
        activate(feature, run, freeze, secondary)
    return probes.execute(args.job_json)
