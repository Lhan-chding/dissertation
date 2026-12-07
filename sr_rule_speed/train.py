"""Opt-in single reference-parameter swap for a formal SR-RULE optimizer update."""
from __future__ import annotations

from functools import wraps
import math

from sr_rule_mechanism.runtime.training_backend import Engine, require


class _OrderedForwards:
    """Keep detached reference scores for this update, in registered row order."""

    def __init__(self, engine, rows):
        self.engine = engine
        self.rows = rows
        self.index = 0
        self.references = []
        self.inputs = []
        self.model_tensors = (*engine.model.parameters(), *engine.model.buffers())

    def _score_references(self):
        backend = self.engine.backend
        ops = self.engine.ops
        policy_sha = backend.policy_sha256
        rng_sha = ops.state_hash(ops.capture_rng())
        # This is the same context manager as the original per-row forward. It
        # copies the LoRAs in place and restores the live policy even on failure.
        with backend._reference_context(self.engine.model, self.engine.reference):
            for row in self.rows:
                tokens, probs = row["tokens"], row["sampler_logprobs"]
                require(tokens == row.get("raw_tokens", tokens)
                        and 0 < len(tokens) == row["completion_token_count"] == len(probs)
                        and all(map(math.isfinite, probs))
                        and row["sampler_logprob_source"] == "actual_generate_raw_logits_selected_token",
                        "Incomplete original trajectory")
                public = dict(row["model_input"], assistant_prefill=row["assistant_prefill"],
                              root=row.get("run_root") or row.get("root"))
                prepared = backend.prepare(public)
                require(row["prompt_tensor_hash"] == prepared["routing"]["input_tensor_hash"],
                        "Teacher input tensors differ from sampled tensors")
                self.inputs.append(prepared)
                self.references.append(backend._forward(prepared, tokens, purpose="training_reference").detach())
        require(backend.policy_sha256 == policy_sha, "Reference pass changed the sampled policy")
        require(ops.state_hash(ops.capture_rng()) == rng_sha,
                "Cannot reorder an RNG-consuming reference forward")

    def __call__(self, row):
        # Native Engine.update authenticates the batch and captures the entry RNG
        # before it asks for the first row. Native policy forward/backward calls
        # are still interleaved one by one, with exactly the original accumulation.
        require(self.index < len(self.rows) and self.rows[self.index] is row, "Training row order changed")
        if self.index == 0:
            self._score_references()
        backend = self.engine.backend
        hook = backend.storage.GPUSavedTensors(self.model_tensors, row_id=row["request_id"])
        with hook.context():
            current = backend._forward(self.inputs[self.index], row["tokens"],
                                       purpose="training_policy", grad=True)
        backend.last_storage_stats = hook.stats
        reference = self.references[self.index]
        self.index += 1
        return current, current.new_tensor(row["sampler_logprobs"]), reference


def _wrap_update(original):
    @wraps(original)
    def update(engine, rows, advantages, inputs_root=None):
        if not engine.run_id.startswith("SRRM20261207/"):
            return original(engine, rows, advantages, inputs_root)
        backend = engine.backend
        ordered = _OrderedForwards(engine, rows)
        # A worker owns one engine and runs updates sequentially. Override only
        # its forward callback for the duration of the frozen update function.
        missing = object()
        previous = vars(backend).get("forward_original", missing)
        backend.forward_original = ordered
        try:
            result = original(engine, rows, advantages, inputs_root)
            require(ordered.index == len(rows), "Native update skipped a training row")
            return result
        finally:
            if previous is missing:
                del backend.forward_original
            else:
                backend.forward_original = previous
    update._srrm_single_reference = True
    return update


def enable():
    """Enable the optimization in this process. E1 and inference keep their original behavior."""
    if not getattr(Engine.update, "_srrm_single_reference", False):
        Engine.update = _wrap_update(Engine.update)
