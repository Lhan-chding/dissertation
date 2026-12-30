"""Regression checks for exact policy-only transfer."""

import importlib.util
import unittest

from .policy_only import compare_bits, verify_payload


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires torch")
class TestPolicyOnly(unittest.TestCase):
    def test_compare_every_bit(self):
        import torch

        policy = {"p": torch.tensor([0.0, 1.0])}
        compare_bits(policy, {"p": torch.nn.Parameter(policy["p"].clone())})
        for changed in (
            {"q": policy["p"]},
            {"p": policy["p"].reshape(1, 2)},
            {"p": policy["p"].double()},
            {"p": torch.tensor([-0.0, 1.0])},
            {"p": torch.tensor([0.0, 1.0 + 2**-23])},
        ):
            with self.assertRaises(ValueError):
                compare_bits(policy, changed)

    def test_payload_fails_closed(self):
        import torch

        policy = {str(i): torch.ones(2) for i in range(496)}
        data = {"policy": policy, "reference_sha256": "ref"}
        receipt = {"policy_sha256": "expected", "reference_sha256": "ref"}

        def matches(_):
            return "expected"

        verify_payload(data, receipt, matches)
        with self.assertRaises(ValueError):
            verify_payload(data, receipt, lambda _: "wrong")
        for changed in (
            dict(data, optimizer={}),
            dict(data, reference_sha256="other"),
            dict(data, policy={}),
            dict(data, policy={**policy, "0": torch.ones(2).half()}),
            dict(data, policy={**policy, "0": torch.tensor([float("nan")])}),
        ):
            with self.assertRaises(ValueError):
                verify_payload(changed, receipt, matches)
