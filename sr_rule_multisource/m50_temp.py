"""Training-side diagnostics only. Native G8 decode with an explicit temperature audit."""

from __future__ import annotations

import argparse
import copy
import fcntl
import math
import os
import time
from collections import Counter
from pathlib import Path

from sr_rule_mechanism.runtime.training import (
    Engine,
    load_json,
    object_sha,
    read_rows,
    require,
    sha,
    write_json,
    write_rows,
)

from . import dev96, step4
from . import m50_panel as panel
from . import pilot_run as pilot

OUT = Path("m50temperature").resolve()
TEMPS = (1.0, 1.2, 1.4)
SOURCE = "generate_processed_scores_after_temperature"
BASE = "actual_generate_raw_logits_selected_token"


def swap(row):
    lines = row["prompt"].splitlines()
    require(
        row["authority"] == "T"
        and row["order"] in ("RT", "TR")
        and lines[3].startswith("REPORT BETA:" if row["order"] == "RT" else "Report T BETA:")
        and len(lines) == 12,
        "Expected retained T",
    )
    lines[3], lines[4] = lines[4], lines[3]
    return dict(
        row,
        order=row["order"][::-1],
        condition=row["order"][::-1],
        key=row["key"] + ".mirror",
        prompt="\n".join(lines),
    )


def schedule(train):
    # Interleave all three temperatures. Never choose an input by its outcomes.
    jobs = []
    for i, row in enumerate(train):
        rows = [row]
        if row["authority"] == "T":
            rows.append(swap(row))
        for v in rows:
            for j in range(3):
                temp = TEMPS[(i + j) % 3]
                jobs.append(
                    dict(row=v, temp=temp, reuse=i if i < 16 and v is row and temp == 1.0 else None)
                )
    require(len(jobs) == 264 and sum(j["reuse"] is not None for j in jobs) == 16, "Incomplete jobs")
    for temp in TEMPS:
        block = [j["row"] for j in jobs if j["temp"] == temp]
        require(
            len(set(r["key"] for r in block)) == 88
            and Counter((r["authority"], r["order"]) for r in block)
            == {(a, o): n for a, n in zip("CRT", (8, 12, 24), strict=True) for o in ("RT", "TR")},
            "Wrong counts",
        )
    return jobs


def register():
    dev96.validate_deps(False)
    require(
        sha(panel.__file__) == load_json(panel.OUT / "registration.json")["code"], "Changed fork"
    )
    train = read_rows(panel.OUT / "train.jsonl")
    dev = read_rows(panel.OUT / "dev.jsonl")
    original = load_json(panel.OUT / "registration.json")
    require(
        original["panels"] == object_sha([train, dev])
        and original["policies"] == {"M50": dev96.M50},
        "Changed panel",
    )
    require(
        {r["root_id"] for r in train}.isdisjoint(r["root_id"] for r in dev),
        "Evaluation contamination",
    )
    jobs = schedule(train)
    spec = dict(
        parent=object_sha(original),
        temperatures=list(TEMPS),
        code=sha(__file__),
        sampler=sha(pilot.__file__),
        schedule=object_sha(jobs),
        policy=dev96.M50,
        reference=original["reference"],
        protocol="temperature-frozen-v1",
    )
    return jobs, spec, original


def check_draw(r, temp):
    n = r["completion_token_count"]
    require(
        n == len(r["tokens"]) == len(r["sampler_logprobs"]) == len(r["base_logprobs"])
        and n > 0
        and all(math.isfinite(x) for x in r["sampler_logprobs"] + r["base_logprobs"])
        and r["sampler_logprob_source"] == SOURCE
        and r["sampling_parameters"]["temperature"] == temp
        and r["score_transform_verified"]
        and (temp == 1.0 or r["base_logprobs"] != r["sampler_logprobs"]),
        "Missing temperature probability audit",
    )


def native_high(engine, row, temp):
    """Preserve native repetition, seed, stopping and protocol. No training backend changes."""
    import torch
    from transformers import StoppingCriteriaList

    require(temp in TEMPS[1:], "Use the registered kernel at 1.0")
    backend = engine.backend
    rt = engine.runtime
    native = backend.native
    public = pilot.public_input(panel.OUT, row)
    safe = {k: public[k] for k in ("image_file", "image_sha256", "prompt")}
    prepared = backend.prepare(public)
    require(
        prepared["chat_text"].endswith("{")
        and prepared["chat_text"].count(public["prompt"]) == 1
        and row["key"] not in prepared["chat_text"],
        "Bad serialization",
    )
    inputs = native._repeat_prompt(prepared["inputs"], 8)
    prompt_len = inputs["input_ids"].shape[-1]
    config = copy.deepcopy(rt.generation_config)
    for key, value in native.generation_recipe(protocol="structured").items():
        setattr(config, key, value)
    config.temperature = temp
    config.num_return_sequences = 1
    helpers = backend.legacy.prefix_helpers(
        "{", native.decode_generated, native.BatchedProtocolStop, backend.cut
    )
    stop = native.BatchedProtocolStop(
        rt.processor.tokenizer, prompt_len, 8, "structured", revision=rt.protocol_revision
    )
    stop.prefill = "{"
    seed = pilot.seed_for(row)
    rng = native.capture_rng()
    before = rt.image_calls
    try:
        native.seed_all(seed)
        rt.model.eval()
        base = rt.model.get_base_model() if hasattr(rt.model, "get_base_model") else rt.model
        for module in (base, getattr(base, "model", None)):
            if module is not None and hasattr(module, "rope_deltas"):
                module.rope_deltas = None
        with torch.no_grad():
            result = rt.model.generate(
                **inputs, generation_config=config, stopping_criteria=StoppingCriteriaList([stop])
            )
        require(rt.image_calls > before and result.sequences.shape[0] == 8, "Missing image or draw")
        seq = result.sequences[:, prompt_len:]
        require(len(result.logits) == len(result.scores) == seq.shape[1], "Missing scores")
        # Confirm what actually reached the sampler, for every token and the full vocabulary.
        orig, actual = [], []
        for n, (logits, scores) in enumerate(zip(result.logits, result.scores, strict=True)):
            require(
                torch.equal(logits.float() / temp, scores.float()), "Additional logits transform"
            )
            idx = seq[:, n : n + 1]
            orig.append(logits.float().log_softmax(-1).gather(1, idx))
            actual.append(scores.float().log_softmax(-1).gather(1, idx))
        orig = torch.cat(orig, dim=1).tolist()
        actual = torch.cat(actual, dim=1).tolist()
        raw = []
        for i, toks in enumerate(seq.tolist()):
            boundary, cut = helpers["first_boundary_token"](
                rt.processor.tokenizer, toks, "structured", revision=rt.protocol_revision
            )
            eos = next((k + 1 for k, tok in enumerate(toks) if tok in rt.eos_ids), None)
            end = min(k for k in (boundary, eos, len(toks)) if k is not None)
            finish = "balanced" if end == boundary else ("eos" if end == eos else "length")
            require(
                (finish != "balanced" or (stop.counts[i] == end and stop.cuts[i] == cut))
                and (finish != "length" or end == 1536)
                and all(t == rt.processor.tokenizer.pad_token_id for t in toks[end:]),
                "Stop mismatch",
            )
            text = native.decode_generated(rt.processor.tokenizer, toks[:end])
            r = dict(
                group_seed=seed,
                draw_seed=seed,
                group_row_index=i,
                group_size=8,
                tokens=toks[:end],
                completion_token_count=end,
                base_logprobs=orig[i][:end],
                sampler_logprobs=actual[i][:end],
                sampler_logprob_source=SOURCE,
                score_transform_verified=True,
                finish_reason=finish,
                truncated=finish == "length",
                model_input=safe,
                input_routing=prepared["routing"],
                prompt_tensor_hash=prepared["routing"]["input_tensor_hash"],
                policy_sha256=backend.policy_sha256,
                reference_sha256=backend.reference_sha256,
                model_snapshot=pilot.SNAPSHOT,
                sampling_parameters=config.to_dict(),
                **helpers["decoded_protocol"](text, "structured", revision=rt.protocol_revision),
            )
            check_draw(r, temp)
            raw.append(r)
        return raw
    finally:
        native.restore_rng(rng)


def normalized(batch):
    return [
        dict(
            r,
            base_logprobs=r["sampler_logprobs"],
            sampler_logprob_source=SOURCE,
            original_probability_source=BASE,
            score_transform_verified=True,
        )
        for r in batch
    ]


def validate(batch, job, spec):
    row, temp = job["row"], job["temp"]
    p = pilot.public_input(panel.OUT, row)
    require(len(batch) == 8, "Not G8")
    for i, r in enumerate(batch):
        check_draw(r, temp)
        rt = r["input_routing"]
        require(
            r["group_seed"] == r["draw_seed"] == pilot.seed_for(row)
            and r["group_row_index"] == i
            and r["group_size"] == 8
            and r["policy_sha256"] == spec["policy"]
            and r["reference_sha256"] == spec["reference"]
            and r["model_snapshot"] == pilot.SNAPSHOT
            and r["model_input"] == {k: p[k] for k in ("prompt", "image_file", "image_sha256")}
            and r["assistant_prefill"] == "{"
            and r["full_text"] == "{" + r["generated_text"]
            and rt["image_token_count"] == 759
            and rt["image_grid_thw"] == [[1, 46, 66]]
            and rt["chat_template_kwargs"] == {"enable_thinking": False}
            and rt["input_float_dtype"] == "float32"
            and r["prompt_tensor_hash"] == rt["input_tensor_hash"]
            and rt["source_image_sha256"] == row["image_sha256"]
            and all(
                r["sampling_parameters"][k] == v
                for k, v in dict(step4.RECIPE, temperature=temp).items()
            ),
            "Changed paired inputs",
        )


def job_id(spec, j):
    return dict(run=object_sha(spec), job=object_sha(j))


def attempt(engine, i, job, spec, original):
    path = OUT / "batches" / f"{i:03d}"
    path.mkdir(parents=True, exist_ok=True)
    with (path / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if (path / "complete.json").exists():
            return
        row, temp = job["row"], job["temp"]
        stamp = job_id(spec, job)
        write_json(path / "intent.json", stamp)
        t = time.monotonic()
        if job["reuse"] is not None:
            src, _ = pilot.trajectory(panel.INITIAL, "M50", job["reuse"], row, original)
            panel.validate_raw(row, src, spec["policy"], spec["reference"])
            raw = normalized(src)
        elif temp == 1.0:
            src = pilot.generate(engine, panel.OUT, row, pilot.seed_for(row), 8)
            panel.validate_raw(row, src, spec["policy"], spec["reference"])
            raw = normalized(src)
        else:
            raw = native_high(engine, row, temp)
        write_rows(path / "raw.jsonl", raw)
        validate(raw, job, spec)
        write_json(
            path / "complete.json",
            dict(
                stamp,
                sha256=sha(path / "raw.jsonl"),
                seconds=time.monotonic() - t,
                device=os.getenv("CUDA_VISIBLE_DEVICES"),
            ),
        )
        print(i, temp, row["authority"], row["order"], round(time.monotonic() - t, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("verify", "generate"))
    ap.add_argument("--worker", type=int, choices=range(5))
    args = ap.parse_args()
    jobs, spec, original = register()
    step4.KIT = panel.OUT
    if args.action == "verify":
        OUT.mkdir(exist_ok=True)
        dev96.stable(OUT / "jobs.jsonl", jobs, True)
        dev96.stable(OUT / "registration.json", spec)
        for i, j in enumerate(jobs):
            if j["reuse"] is not None:
                attempt(None, i, j, spec, original)
        return
    require(
        load_json(OUT / "registration.json") == spec and args.worker is not None,
        "Changed registration",
    )
    import torch

    require(
        torch.cuda.device_count() == 1
        and torch.cuda.get_device_name() == "NVIDIA A100-SXM4-80GB"
        and torch.cuda.mem_get_info()[0] >= 74 * 1024**3,
        "Need idle A100",
    )
    w = args.worker
    with (OUT / f".worker-{w}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        t = time.monotonic()
        assets = pilot.assets(Path("direct").resolve(), Path("model").resolve())
        engine = Engine(
            assets[0], assets[1], "b0", OUT / "workers" / str(w), pilot.SEED, f"M50-temp-{w}"
        )
        panel.init(engine, assets)
        engine.runtime.identity.update(experiment_id="M50-temperature", arm="M50")
        for i, j in enumerate(jobs):
            attempt(engine, i, j, spec, original)
        require(
            not engine.step
            and not engine.optimizer.state
            and engine.backend.policy_sha256 == dev96.M50,
            "Update detected",
        )
        write_json(
            OUT / f"worker-{w}.json",
            dict(
                seconds=time.monotonic() - t,
                peak=torch.cuda.max_memory_allocated(),
                device=os.environ["CUDA_VISIBLE_DEVICES"],
            ),
        )


if __name__ == "__main__":
    main()
