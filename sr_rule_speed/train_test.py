"""CPU regression for reference-copy, row ordering, exception restore, and E1 isolation."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
import unittest

import torch

from sr_rule_mechanism.runtime.backend import Backend
from .train import _wrap_update


class ToyBackend:
    forward_original = Backend.forward_original

    def __init__(self):
        self.model = torch.nn.Linear(1, 1, bias=False)
        self.model.weight.data.fill_(0.5)
        self.reference = {"weight": torch.tensor([[0.25]])}
        self.storage = SimpleNamespace(GPUSavedTensors=self.hook)
        self.order = []
        self.swaps = 0
        self.failure = None

    @staticmethod
    def hook(parameters, *, row_id):
        return SimpleNamespace(context=nullcontext, stats={})

    @property
    def policy_sha256(self):
        return self.model.weight.detach().item()

    @contextmanager
    def _reference_context(self, model, reference):
        current = model.weight.detach().clone()
        with torch.no_grad():
            model.weight.copy_(reference["weight"])
        self.swaps += 1
        try:
            yield
        finally:
            with torch.no_grad():
                model.weight.copy_(current)

    def prepare(self, public):
        return {"routing": {"input_tensor_hash": public["prompt"]}}

    def _forward(self, prepared, tokens, *, purpose, grad=False):
        self.order.append((purpose, tokens[0]))
        if self.failure == (purpose, tokens[0]):
            raise ValueError("injected")
        with torch.set_grad_enabled(grad):
            return self.model(torch.tensor([[1.0 + token / 100] for token in tokens])).flatten()


def engine(run_id="SRRM20261207/A_TIES/b0/r1/ALIGN"):
    backend = ToyBackend()
    return SimpleNamespace(backend=backend, model=backend.model, reference=backend.reference,
                           ops=SimpleNamespace(capture_rng=torch.get_rng_state, state_hash=lambda x:bytes(x.tolist())),
                           run_id=run_id)


def fixtures():
    return [dict(tokens=[i], raw_tokens=[i], sampler_logprobs=[-1.], completion_token_count=1,
                 sampler_logprob_source="actual_generate_raw_logits_selected_token", assistant_prefill="{",
                 model_input={"prompt":str(i//8)}, prompt_tensor_hash=str(i//8),
                 request_id=str(i))
            for i in range(128)]


def update_runtime(eng, rows, advantages, inputs_root=None):
    optimizer = torch.optim.AdamW(eng.model.parameters(), lr=1e-3, foreach=False)
    traces = []
    for row, advantage in zip(rows, advantages, strict=True):
        current, sampler, reference = eng.backend.forward_original(row)
        ((current - reference).square().mean() * advantage / 128).backward()
        traces.append((current.item(), sampler.item(), reference.item()))
    optimizer.step()
    return traces, eng.model.weight.item(), eng.model.weight.grad.item()


class SingleReferenceTest(unittest.TestCase):
    def test_equivalence_and_order(self):
        a, b = engine(), engine()
        rows, advantages = fixtures(), [(-1.)**i for i in range(128)]
        previous_rng = torch.get_rng_state()
        expected = update_runtime(a, rows, advantages)
        actual = _wrap_update(update_runtime)(b, rows, advantages)
        self.assertEqual(expected, actual)
        self.assertTrue(torch.equal(previous_rng, torch.get_rng_state()))
        self.assertEqual(a.backend.swaps, 128)
        self.assertEqual(b.backend.swaps, 1)
        self.assertEqual(b.backend.order, [(purpose, i) for purpose in ("training_reference", "training_policy")
                                           for i in range(128)])
        self.assertEqual(b.backend.reference["weight"].item(), 0.25)
        self.assertNotIn("forward_original", vars(b.backend))

    def test_reference_failure(self):
        target = engine()
        target.backend.failure = ("training_reference", 7)
        with self.assertRaisesRegex(ValueError, "injected"):
            _wrap_update(update_runtime)(target, fixtures(), [1.] * 128)
        self.assertEqual(target.backend.policy_sha256, 0.5)
        self.assertIsNone(target.model.weight.grad)
        self.assertNotIn("forward_original", vars(target.backend))

    def test_shadow_update_uses_original(self):
        target = engine("e1/update/anchor/75/ZERO")
        _wrap_update(update_runtime)(target, fixtures(), [0.] * 128)
        self.assertEqual(target.backend.swaps, 128)


if __name__ == "__main__":
    unittest.main()
