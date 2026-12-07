"""Two-device SR-RULE runtime over the bundled native Qwen sampling and FP32 math."""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace


def _module(name, root):
    module = importlib.import_module(name)
    if Path(module.__file__).resolve() != root / (name.replace(".", "/") + ".py"):
        raise RuntimeError(f"Unexpected implementation of {name}: {module.__file__}")
    return module


def native_source(bundle, override=None):
    """Use the complete production tree, including authenticated non-Python assets."""
    bundle = Path(bundle)
    attested = json.loads((bundle / "reference/provenance/RUN_BINDING.json").read_text())
    origin = Path(attested["native_code_root"]) / "src"
    root = Path(override or origin).resolve(strict=True)
    for row in attested["source_files"]:
        rel = Path(row["path"]).relative_to(origin)
        if hashlib.sha256((root / rel).read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Changed native source {rel}")
    support = root.parent / "docs/sr_f1/package"
    for relative, digest in (
        ("PACKAGE_SHA256.json", "832e6cb387af2b0525b55cd076c5a0eb7ad87dd697c42e67b81f194ea580fa65"),
        ("reference/semantic_contract.py", "8e9e3ecd67a3c301fd804e21b1d2569766c77c147e1b0c6e6c0b3be7f0577dd7"),
    ):
        if hashlib.sha256((support / relative).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed native SR-F1 dependency {relative}")
    return root


def _public(public):
    safe = {key: public[key] for key in ("prompt", "image_file", "image_sha256")}
    root = public.get("root") or public.get("run_root")
    if root is None and safe["image_file"] and Path(safe["image_file"]).is_absolute():
        root = Path(safe["image_file"]).parent
    root = Path(root or ".").resolve(strict=True)
    return safe, root, public.get("assistant_prefill", "{")


class Backend:
    def __init__(self, bundle, bindings, parent, output):
        if isinstance(bindings, (str, Path)):
            bindings = json.loads(Path(bindings).read_text())
        assets = bindings["starts"][parent]
        self.bundle = Path(bundle).resolve(strict=True)
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        deps = self.bundle / "reference/cluster_sources/locked_dependencies"
        native = native_source(self.bundle, bindings.get("native_src"))
        legacy = deps / "legacy_files"
        sys.path[:0] = [str(native), str(legacy)]
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        core = _module("mm_core.training", native)
        train = _module("sr_f3_ce.training", native)
        self.native_ops = SimpleNamespace(**{
            name: getattr(module, name)
            for module, names in [(core, ("trainable_state", "state_hash", "capture_rng", "restore_rng")),
                                  (train, ("fresh_optimizer", "finite_tree", "validate_optimizer", "validate_optimizer_state"))]
            for name in names
        })
        self.native = _module("sr_f6.runtime", native)
        self.storage = _module("diagnostics.gpu_capacity_v2", legacy)
        self.legacy = _module("gpu_production_v2.backend", legacy)
        base = _module("sr_f5.runtime", native).Runtime
        mm = _module("mm_dev.runtime", native)
        self._reference_context = mm.reference_parameters
        self.cut = _module("sr_f1.json_protocol", native).balanced_cut
        mm.configure_audited_backend()
        import torch
        if torch.cuda.device_count() == 1:
            self.hardware = {"gpu_names": [torch.cuda.get_device_name(0)], "mode": "single_inference"}
        else:
            self.hardware = self.storage.validate_gpu_pair()
        backend = self

        class CampaignRuntime(base):
            def prepare_input(self, model_input, run_root, *, protocol):
                if model_input != backend._active_input or Path(run_root) != backend._active_root:
                    raise ValueError("Native sampling request differs from its prepared public input")
                return backend._prepared

            def reserve(self, kind, count, **metadata):
                backend.accounting[kind] = backend.accounting.get(kind, 0) + count

        self.accounting = {}
        adapter = Path(assets["parent_adapter"])
        self.native.seed_all(self.native.seed_for(20261207, "load", parent))
        rt = CampaignRuntime(str(bindings["base_model"]), adapter_path=str(adapter),
                             output_root=self.output, protocol_revision="v2", account=None)
        self.runtime = rt
        self.native.configure_parent_training(rt, parent_adapter_config=json.loads((adapter / "adapter_config.json").read_text()))
        original_dtype = rt.identity["dtype"]
        self.model = rt.model.float().eval()
        rt._srf5_numerics = dict(self.native.NUMERICS_V2)
        for key, value in self.native.generation_recipe().items():
            setattr(rt.generation_config, key, value)
        rt.identity.update(experiment_id="SR-RULE-MECHANISM-20261207", parent_id=parent,
                           runtime_recipe="SR-RULE-native-full-sequence-1536",
                           generation_config_expanded=rt.generation_config.to_dict(),
                           dtype="float32", input_float_dtype="float32", probability_dtype="float32",
                           model_cast_from_dtype=original_dtype, forward_parameter_dtypes=["float32"],
                           forward_float_buffer_dtypes=["float32"], numerics=rt._srf5_numerics,
                           snapshot="c202236235762e1c871ad0ccb60c8ee5ba337b9a", step=0)
        self._trainables = [p for p in self.model.parameters() if p.requires_grad]
        self._policy_versions = None
        self.reference = core.trainable_state(self.model)
        self.reference_sha256 = core.state_hash(self.reference)
        if len(self.reference) != 496 or self.reference_sha256 != assets["reference_sha256"]:
            raise ValueError("Original parent adapter tensor identity differs")
        if assets["checkpoint"]:
            checkpoint = rt.torch.load(assets["checkpoint"], map_location="cpu", weights_only=True)
            if checkpoint["reference_sha256"] != self.reference_sha256:
                raise ValueError("Checkpoint belongs to another reference")
            self.load_policy(checkpoint["policy"])
        if self.policy_sha256 != assets["policy_sha256"]:
            raise ValueError("Genesis policy tensor identity differs")
        rt.identity.update(policy_hash=assets["policy_sha256"], reference_hash=self.reference_sha256)
        self.optimizer, self.scheduler = train.fresh_optimizer(self.model)
        self._prepared_key = None

    @property
    def policy_sha256(self):
        # Model updates and checkpoint copies bump the autograd version, so
        # immutable evaluation endpoints need only one CPU tensor hash.
        versions = tuple(p._version for p in self._trainables)
        if versions != self._policy_versions:
            self._policy_hash = self.native_ops.state_hash(self.native_ops.trainable_state(self.model))
            self._policy_versions = versions
        return self._policy_hash

    def load_policy(self, policy):
        params = {k: p for k, p in self.model.named_parameters() if p.requires_grad}
        if set(params) != set(policy):
            raise ValueError("Policy inventory differs")
        with self.runtime.torch.no_grad():
            for name, p in params.items():
                value = policy[name]
                if p.shape != value.shape or p.dtype != value.dtype:
                    raise ValueError(f"Invalid policy tensor {name}")
                p.copy_(value)

    def prepare(self, public):
        safe, root, prefix = _public(public)
        key = (root, *safe.values(), prefix)
        if key != self._prepared_key:
            self._prepared = self.legacy.prepare_public_input(
                self.runtime, dict(safe, assistant_prefill=prefix), root)
            self._prepared_key = key
        self._active_input, self._active_root = safe, root
        return self._prepared

    def generate(self, public, group_seed, draw_seeds):
        """Initialize a single native batched RNG from group_seed, retain draw IDs separately."""
        if len(draw_seeds) not in (1, 8) or any(type(s) != int or not 0 <= s < 2**63 for s in (group_seed, *draw_seeds)):
            raise ValueError("Expected one or eight registered draws")
        self.prepare(public)
        safe, root, prefix = _public(public)
        native = self.native
        helpers = self.legacy.prefix_helpers(prefix, native.decode_generated, native.BatchedProtocolStop, self.cut)
        # Historical prefix adapter imposed a one-row limit. The base stop tracks
        # each row's first boundary independently, including the assigned prefill.
        class PrefixStop(native.BatchedProtocolStop):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.prefill = prefix

        helpers["BatchedProtocolStop"] = PrefixStop
        kernel = self.legacy.bind_native_kernel(native.Runtime._generate_native_group, helpers)
        rows = kernel(self.runtime, safe, root, [group_seed, *draw_seeds[1:]], protocol="structured")
        policy_hash = self.policy_sha256
        for row, draw_seed in zip(rows, draw_seeds, strict=True):
            row.update(seed=draw_seed, draw_seed=draw_seed, policy_sha256=policy_hash,
                       reference_sha256=self.reference_sha256,
                       model_snapshot=self.runtime.identity["snapshot"])
        return rows

    def _forward(self, prepared, tokens, *, purpose, grad=False, context_length=None):
        rt = self.runtime
        if not tokens or len(tokens) > 1536:
            raise ValueError("Invalid number of target tokens")
        inputs = dict(prepared["inputs"])
        prompt_len = inputs["input_ids"].shape[-1] if context_length is None else context_length
        target = inputs["input_ids"].new_tensor([tokens])
        for key, extension in (("input_ids", target), ("attention_mask", rt.torch.ones_like(target)),
                               ("mm_token_type_ids", rt.torch.zeros_like(target))):
            inputs[key] = rt.torch.cat((inputs[key][:, :prompt_len], extension), dim=-1)
        return rt._native_forward(inputs, completion_start=prompt_len, lengths=[len(tokens)], purpose=purpose, grad=grad)[0]

    def forward_original(self, row):
        probs, tokens = row["sampler_logprobs"], row["tokens"]
        if (tokens != row.get("raw_tokens", tokens) or len(tokens) != len(probs)
                or len(tokens) != row["completion_token_count"] or not all(map(math.isfinite, probs))
                or row["sampler_logprob_source"] != "actual_generate_raw_logits_selected_token"):
            raise ValueError("Incomplete original trajectory")
        public = dict(row["model_input"], assistant_prefill=row["assistant_prefill"],
                      root=row.get("run_root") or row.get("root"))
        prepared = self.prepare(public)
        if row["prompt_tensor_hash"] != prepared["routing"]["input_tensor_hash"]:
            raise ValueError("Teacher input tensors differ from sampled tensors")
        with self._reference_context(self.model, self.reference):
            reference = self._forward(prepared, tokens, purpose="training_reference").detach()
        hook = self.storage.GPUSavedTensors((*self.model.parameters(), *self.model.buffers()),
                                             row_id=row.get("request_id") or row["prompt_tensor_hash"])
        with hook.context():
            current = self._forward(prepared, tokens, purpose="training_policy", grad=True)
        self.last_storage_stats = hook.stats
        return current, current.new_tensor(probs), reference

    def candidates(self, public, texts):
        """Score jointly tokenized continuations from a shared, actual prompt boundary."""
        prepared = self.prepare(public)
        prefix = public["assistant_prefill"]
        tokenizer = self.runtime.processor.tokenizer
        context_ids = prepared["inputs"]["input_ids"][0].tolist()
        base = prepared["routing"]["base_prompt_token_count"]
        prefix_ids = context_ids[base:]
        safe, root, _ = _public(public)
        arguments = self.runtime._processor_arguments(safe, root, prepared["chat_text"])
        encoded = []
        for text in texts:
            joint = self.runtime.processor(**dict(arguments, text=[prepared["chat_text"] + text]))
            full_ids = joint["input_ids"][0].tolist()
            if full_ids[:base] != context_ids[:base]:
                raise ValueError("Candidate changed the native multimodal chat context")
            encoded.append(full_ids[base:])
        boundary = len(prefix_ids)
        for ids in encoded:
            n = 0
            while n < min(boundary, len(ids)) and prefix_ids[n] == ids[n]:
                n += 1
            boundary = n
        results = []
        for ids, text in zip(encoded, texts, strict=True):
            decoded = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            if decoded != prefix + text:
                raise ValueError("Merged candidate decoding differs")
            target = ids[boundary:]
            vec = self._forward(prepared, target, purpose="finite_candidate", context_length=base + boundary)
            logprobs = vec.detach().cpu().tolist()
            if not all(map(math.isfinite, logprobs)):
                raise ValueError("Nonfinite candidate probability")
            results.append(dict(logprob=math.fsum(logprobs), token_count=len(target), tokens=target,
                                token_logprobs=logprobs, context_token_ids=context_ids[:base + boundary],
                                merged_decoded=decoded))
        return results

    def candidate(self, public, candidate_text):
        return self.candidates(public, [candidate_text])[0]
