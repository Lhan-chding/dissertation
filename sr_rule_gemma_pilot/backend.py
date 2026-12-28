"""Bridge the locked driver to the original native G8 sampler, scorer and optimizer."""

import importlib
import json
import os
import re
import sys
import time
from pathlib import Path

import peft
import torch
import transformers
from gpu_production_v2.backend import bind_native_kernel, prefix_helpers
from locked import BASE, DATA, MODEL, SEED, pilot
from mm_core.training import state_hash, trainable_state
from mm_dev.runtime import configure_audited_backend
from peft import LoraConfig, get_peft_model
from sr_f1.json_protocol import balanced_cut
from sr_f6 import runtime
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

from sr_rule_feedback.common import read as load
from sr_rule_feedback.common import require, save, sha
from sr_rule_gemma_pilot import oracle, step
from sr_rule_gemma_pilot.preflight import REV, ROOT_DIR, SNAP, digest, encode, tensor_hash

SEAL = {
    "chat_template.jinja": "0a2c8073c878ab1da004bee933a998606537bbb62016310352c7285c3f01c5b5",
    "config.json": "1b28f3d2c3100f6c594754b81107428bd7b822a7f48272ca681dae9d2ec38330",
    "generation_config.json": "d4226bbe3117d2d253ba4609720ba82c6c4ce4627a9a6ae05387c78983ac03de",
    "model.safetensors": "2db5482b20d746879bb3ef79b5203e9075a2e2b98f54ec7c2f281c1477ddc550",
    "processor_config.json": "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c",
    "tokenizer.json": "ab26b2add729e6f645bd869f228f14190a06615538f3be6f7786f33d13d78ad2",
    "tokenizer_config.json": "9f4fec4b1dc6ecddf8f4a92e9caea5971c0e67d81309f3f9066a2bee8c362633",
}


def projections(base):
    pattern = (
        r"model\.language_model\.layers\.(\d+)\.(self_attn\.[qkvo]_proj|mlp\.(?:up|down|gate)_proj)"
    )
    layers = {}
    targets = []
    for name, module in base.named_modules():
        match = re.fullmatch(pattern, name)
        if match:
            require(isinstance(module, torch.nn.Linear), name)
            layers.setdefault(int(match[1]), set()).add(match[2])
            targets.append(name)
    always = {
        "self_attn.q_proj",
        "self_attn.o_proj",
        "mlp.up_proj",
        "mlp.down_proj",
        "mlp.gate_proj",
    }
    require(
        set(layers) == set(range(base.config.text_config.num_hidden_layers))
        and all(always <= names for names in layers.values()),
        "Missing decoder projections",
    )
    return targets


def code_hashes():
    modules = (
        "sr_f6.runtime",
        "sr_f6.objective",
        "sr_f5.training",
        "sr_f3_ce.training",
        "sr_f3_ce.runtime",
        "sr_f1.json_protocol",
        "mm_core.training",
        "mm_dev.runtime",
        "gpu_production_v2.backend",
        "runtime_contract",
        "sr_rule_feedback.train",
        "sr_rule_mechanism.runtime.training",
        "transformers.models.gemma4.modeling_gemma4",
        "transformers.generation.utils",
    )
    hashes = {k: sha(importlib.import_module(k).__file__) for k in modules}
    for file in ("backend.py", "preflight.py", "step.py", "oracle.py", "launch.sh"):
        hashes[file] = sha(Path(__file__).with_name(file))
    return {**hashes, **oracle.source_hashes(), "kit": sha(BASE / "SHA256SUMS")}


def open_g0(*, out, model, seed):
    require(
        model == MODEL and seed == SEED and out.resolve() == ROOT_DIR / "pilot", "Outside pilot"
    )
    require(
        os.environ.get("SLURM_JOB_ID") and torch.cuda.device_count() == 1, "One Slurm GPU required"
    )
    return Engine(out)


class Engine:
    protocol_revision = "v2"
    torch = torch
    image_calls = 0

    def __init__(self, out):
        self.out = out
        self.job = os.environ["SLURM_JOB_ID"]
        self.traces = out / "traces"
        self.traces.mkdir(exist_ok=True)
        self.proof = load(ROOT_DIR / "logs/preflight.json")
        t = time.monotonic()
        require({p.name: sha(p) for p in SNAP.iterdir()} == SEAL, "Snapshot mismatch")
        checked = time.monotonic()
        print("verified", REV, checked - t)
        numerical = configure_audited_backend()
        runtime.seed_all(SEED)
        self.processor = AutoProcessor.from_pretrained(SNAP, local_files_only=True)
        base, info = Gemma4ForConditionalGeneration.from_pretrained(
            SNAP,
            local_files_only=True,
            dtype=torch.float32,
            attn_implementation="eager",
            device_map={"": "cuda:0"},
            output_loading_info=True,
        )
        print("loading", str(info)[:900])
        require(
            not any(
                info.get(k)
                for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
            ),
            "Unmatched model tensors",
        )
        targets = projections(base)
        self.model = (
            get_peft_model(
                base,
                LoraConfig(
                    r=8,
                    lora_alpha=16,
                    lora_dropout=0,
                    target_modules=targets,
                    init_lora_weights=True,
                    bias="none",
                ),
            )
            .float()
            .eval()
        )
        params = {k: p for k, p in self.model.named_parameters() if p.requires_grad}
        require(
            set(params)
            == {f"base_model.model.{k}.lora_{s}.default.weight" for k in targets for s in "AB"}
            and all(p.dtype == torch.float32 and p.is_cuda for p in self.model.parameters())
            and all(not torch.count_nonzero(p) for k, p in params.items() if ".lora_B." in k)
            and not any(m.training for m in self.model.modules()),
            "Unexpected Gemma state",
        )
        self.params = list(params.values())
        state = trainable_state(self.model)
        self.adapter_hash = state_hash(state)
        self.versions = [p._version for p in self.params]
        self.g0 = digest([MODEL, REV, SEAL, self.adapter_hash])
        original = out / "g0.pt"
        if not original.exists():
            tmp = original.with_suffix(".tmp")
            torch.save(state, tmp)
            os.replace(tmp, original)
        require(
            state_hash(torch.load(original, map_location="cpu", weights_only=True))
            == self.adapter_hash,
            "g0 changed",
        )
        self.generation_config = base.generation_config
        for k, v in runtime.generation_recipe().items():
            setattr(self.generation_config, k, v)
        self.eos_ids = self.generation_config.eos_token_id
        tok = self.processor.tokenizer
        require(
            self.eos_ids == [1, 106, 50]
            and tok.bos_token_id == self.generation_config.bos_token_id == 2
            and tok.pad_token_id == self.generation_config.pad_token_id == 0,
            "Special tokens",
        )
        self.protocol = json.loads(
            json.dumps(
                dict(
                    model=MODEL,
                    revision=REV,
                    files=SEAL,
                    code=code_hashes(),
                    plan=load(BASE / "config/plan.json"),
                    seed=SEED,
                    torch=torch.__version__,
                    cuda=torch.version.cuda,
                    python=sys.version,
                    transformers=transformers.__version__,
                    peft=peft.__version__,
                    gpu=torch.cuda.get_device_name(),
                    attention=base.config.text_config._attn_implementation,
                    numerics=numerical,
                    generation=self.generation_config.to_dict(),
                    processor=load(SNAP / "processor_config.json"),
                    targets=targets,
                    trainable={k: list(v.shape) for k, v in params.items()},
                    parameter_count=sum(p.numel() for p in params.values()),
                    init="PEFT default Kaiming A, zero B",
                    adapter=self.adapter_hash,
                )
            )
        )
        require(self.protocol["attention"] == "eager", "Attention")
        self.ident = dict(model=MODEL, g0_sha256=self.g0, protocol_sha256=digest(self.protocol))
        save(out / "protocol.json", self.protocol, immutable=True)
        base.model.vision_tower.register_forward_hook(self._vision)
        get_processors = base._get_logits_processor

        def inspect_processors(*args, **kwargs):
            processors = get_processors(*args, **kwargs)
            self.processors = [type(x).__name__ for x in processors]
            require(not self.processors, "Unexpected logits transform")
            return processors

        base._get_logits_processor = inspect_processors
        generate = self.model.generate

        def measured_generate(*args, **kwargs):
            torch.cuda.synchronize()
            start = time.monotonic()
            result = generate(*args, **kwargs)
            torch.cuda.synchronize()
            self.generate_seconds = time.monotonic() - start
            return result

        self.model.generate = measured_generate
        rows, jobs = pilot()
        self.meta = {d["key"]: d for d in rows}
        self.jobs = {d["key"]: d for d in jobs}
        self.checked = set()
        helpers = prefix_helpers(
            "{", runtime.decode_generated, runtime.BatchedProtocolStop, balanced_cut
        )

        class Stop(runtime.BatchedProtocolStop):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.prefill = "{"

        helpers["BatchedProtocolStop"] = Stop
        self.kernel = bind_native_kernel(runtime.Runtime._generate_native_group, helpers)
        torch.cuda.synchronize()
        save(
            out / f"load_{self.job}.json",
            dict(
                snapshot_seconds=checked - t,
                load_seconds=time.monotonic() - checked,
                peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
                identity=self.ident,
            ),
        )
        print("loaded", self.ident, len(targets), self.protocol["parameter_count"])

    def _vision(self, module, args, output):
        self.image_calls += 1

    def identity(self):
        require(self.versions == [p._version for p in self.params], "Shared adapter mutated")
        return self.ident.copy()

    def current_adapter_identity(self):
        return self.adapter_hash

    def stable_model_identity(self):
        return self.identity()

    def regression(self, pairs):
        proof = oracle.regression(pairs)
        require(proof == self.proof["regression"], "Scoring drift")
        save(self.out / "regression.json", proof, immutable=True)
        self.regressed = True

    def reserve(self, kind, count, **metadata):
        if kind == "completion_attempts":
            require(
                count == self.job_spec["n"] and str(metadata["group_seed"]) == self.job_spec["rng"],
                "G8 stream",
            )
            print("attempt", self.job_spec["key"], count, time.time())

    def prepare_input(self, safe, root, *, protocol):
        require(
            safe == self.safe and protocol == "structured" and root == DATA,
            "Different generation request",
        )
        return self.prepared

    def sample(self, *, public, n, rng, key):
        job = self.jobs[key]
        require(
            self.regressed
            and {**public, "key": key, "phase": job["phase"], "n": n, "rng": str(rng)} == job
            and set(public) == {"image", "prompt", "assistant_prefill"},
            "Not registered",
        )
        path = self.traces / (key + ".pt")
        if path.exists():
            return self.trace(key)["rows"]
        meta = self.meta[key]
        seeds = list(map(int, meta.get("draw_seeds", meta.get("seeds"))))
        self.job_spec = job
        self.safe = dict(
            prompt=public["prompt"],
            image_file="img/" + meta["image_sha256"] + ".png",
            image_sha256=meta["image_sha256"],
        )
        torch.cuda.reset_peak_memory_stats()
        inputs, routing = encode(self.processor, public)
        require(
            routing["input_tensor_hash"] == self.proof["inputs"][key]["input_tensor_hash"],
            "Encoding drift",
        )
        self.prepared = dict(inputs={k: v.cuda() for k, v in inputs.items()}, routing=routing)
        self.processors = None
        before = self.image_calls
        torch.cuda.synchronize()
        t = time.monotonic()

        # The historical kernel sets one seed, repeats all input tensors together,
        # and checks raw vs transformed logits, prefix cut, EOS and row padding.
        def preserve_invalid(row):
            if row["technical_validation_errors"]:
                save(self.out / f"invalid_{self.job}_{key}_{row['group_row_index']}.json", row)

        rows = self.kernel(
            self,
            self.safe,
            DATA,
            [rng, *seeds[1:]],
            protocol="structured",
            on_completion=preserve_invalid,
        )
        torch.cuda.synchronize()
        seconds = time.monotonic() - t
        require(
            self.processors == [] and self.image_calls > before,
            "Missing visual pass or sampler evidence",
        )
        for r, seed in zip(rows, seeds, strict=True):
            r.update(
                seed=seed,
                draw_seed=seed,
                policy_sha256=self.adapter_hash,
                reference_sha256=self.adapter_hash,
                model_snapshot=REV,
                old_input_id=meta["old_input_id"],
                protocol_sha256=self.ident["protocol_sha256"],
                trace_file=str(path),
                job_id=self.job,
            )
        record = dict(
            identity=self.identity(),
            key=key,
            inputs=inputs,
            rows=rows,
            ids=[r["tokens"] for r in rows],
            logps=[r["sampler_logprobs"] for r in rows],
            seconds=seconds,
            generate_seconds=self.generate_seconds,
            visual_calls=self.image_calls - before,
            processors=self.processors,
            peak_GiB=torch.cuda.max_memory_allocated() / 2**30,
            reserved_GiB=torch.cuda.max_memory_reserved() / 2**30,
        )
        tmp = path.with_suffix(".tmp")
        torch.save(record, tmp)
        os.replace(tmp, path)
        return rows

    def trace(self, key):
        path = self.traces / (key + ".pt")
        receipt = path.with_suffix(".json")
        record = torch.load(path, map_location="cpu", weights_only=True)
        require(record["key"] == key and record["identity"] == self.identity(), "Trace identity")
        proof = {
            k: record[k]
            for k in (
                "seconds",
                "generate_seconds",
                "visual_calls",
                "processors",
                "peak_GiB",
                "reserved_GiB",
            )
        }
        save(receipt, dict(**proof, sha256=sha(path), size=path.stat().st_size), immutable=True)
        return record

    def score(self, *, case, raw, draw):
        start = time.monotonic()
        result = oracle.score(case, raw, draw)
        with (self.out / f"scoring_{self.job}.jsonl").open("a") as f:
            print(
                json.dumps(dict(key=case["key"], draw=draw, seconds=time.monotonic() - start)),
                file=f,
            )
        return result

    def check_trace(self, key, receipt):
        rec = self.trace(key)
        job = self.jobs[key]
        meta = self.meta[key]
        seeds = meta.get("seeds", meta.get("draw_seeds"))
        h = tensor_hash(rec["inputs"])
        require(
            len(receipt["items"]) == job["n"]
            and rec["visual_calls"] > 0
            and rec["processors"] == []
            and h == self.proof["inputs"][key]["input_tensor_hash"],
            "Incomplete generation",
        )
        for i, item in enumerate(receipt["items"]):
            r = item["r"]
            require(
                item["draw"] == i == r["group_row_index"]
                and r["group_size"] == job["n"]
                and str(r["group_seed"]) == job["rng"]
                and str(r["draw_seed"]) == seeds[i]
                and r["prompt_tensor_hash"] == h
                and r["full_text"] == "{" + r["generated_text"]
                and r["generation_status"] == "COMPLETE"
                and not r["technical_validation_errors"]
                and r["tokens"] == rec["ids"][i]
                and r["sampler_logprobs"] == rec["logps"][i]
                and digest(r) == digest(rec["rows"][i])
                and digest(item["s"]) == digest(oracle.score(meta, r, i)),
                "Trace or score mismatch",
            )
        if key in ("A.DEV.0000", "B.DEV.0000") and key not in self.checked:
            self.smoke(key, rec)
        self.checked.add(key)
        print(
            "verified",
            key,
            round(rec["seconds"], 2),
            [i["s"]["json_valid"] for i in receipt["items"]],
            [i["s"]["J_train"] for i in receipt["items"]],
        )

    @torch.no_grad()
    def smoke(self, key, rec):
        """Replay the very first DEV draw from its IDs. No new answer or optimization."""
        from sr_f5.training import numerical_audit

        path = self.out / f"smoke_{key}.json"
        if path.exists():
            saved = load(path)
            require(saved["trace"] == sha(self.traces / (key + ".pt")), "Smoke trace changed")
            diag = saved["numerics"]
        else:
            torch.cuda.synchronize()
            start = time.monotonic()
            tokens = rec["ids"][0]
            teacher = step._forward(self.model, rec["inputs"], tokens).tolist()
            diag = numerical_audit(
                [
                    dict(
                        row_id=key,
                        qid=key,
                        tokens=tokens,
                        train_logprobs=teacher,
                        reference_logprobs=teacher,
                        sampler_logprobs=rec["logps"][0],
                    )
                ]
            )
            save(
                path,
                dict(
                    trace=sha(self.traces / (key + ".pt")),
                    numerics=diag,
                    seconds=time.monotonic() - start,
                    teacher_is_g0=True,
                ),
                immutable=True,
            )
        require(
            diag["status"] == "FINITE"
            and diag["sampler_train_mean_absolute_difference"] <= 0.01
            and diag["sampler_train_max_absolute_difference"] <= 5
            and diag["tis_truncated_fraction"] <= 0.01,
            "First DEV sampler/teacher mismatch",
        )

    def fork_one_step(self, *, task, groups):
        require(
            self.checked >= {k for k, r in self.meta.items() if r["task"] == task},
            "Incomplete task",
        )
        require(state_hash(trainable_state(self.model)) == self.adapter_hash, "g0 mismatch")
        print("U", task, time.time())
        proof = step.fork_one_step(self, task, groups)
        require(state_hash(trainable_state(self.model)) == self.adapter_hash, "g0 changed")
        return dict(
            proof,
            snapshot_locked=True,
            visual_forward=True,
            prefix_once=True,
            scorer_regression=self.regressed,
            group_rng=True,
        )

    def check_update(self, *, task, receipt):
        step.check_update(self, task, receipt)
