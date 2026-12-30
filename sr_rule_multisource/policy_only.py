"""Lossless, inference-only export from the two registered B_VALUES checkpoints."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

COMMITS = {
    "START": "5b74f9d9f9c84601e5d00f9adde815e1ceacf7ad2937fa69224c124c762af695",
    "M50": "5e7add3cbd1942b50c42a615d4eb70e1ced58b0dfd040ba06afc8b2a31b77b67",
}
STEPS = {"START": 0, "M50": 24}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def compare_bits(original, restored):
    """Compare FP32 bytes, including signed zero, without any tolerance or cast."""
    import torch

    if original.keys() != restored.keys():
        raise ValueError("Changed parameter names")
    for name, expected in original.items():
        actual = restored[name].detach().cpu().contiguous()
        expected = expected.detach().cpu().contiguous()
        if (
            expected.shape != actual.shape
            or actual.dtype != expected.dtype
            or actual.dtype != torch.float32
            or not torch.equal(expected.view(torch.uint8), actual.view(torch.uint8))
        ):
            raise ValueError(f"Changed parameter {name}")


def verify_payload(data, receipt, state_hash):
    import torch

    if set(data) != {"policy", "reference_sha256"}:
        raise ValueError("Unexpected inference payload")
    policy = data["policy"]
    if (
        data["reference_sha256"] != receipt["reference_sha256"]
        or len(policy) != 496
        or any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in policy.values())
        or state_hash(policy) != receipt["policy_sha256"]
    ):
        raise ValueError("Inference tensors do not match the historical policy")


def export(source, target):
    """Run on the source host. The original checkpoints are never rewritten."""
    import torch
    from mm_core.training import state_hash

    target.mkdir(mode=0o700, parents=True, exist_ok=False)
    for arm, step in STEPS.items():
        folder = source / f"step-{step:03d}"
        marker, checkpoint = folder / "COMMIT.json", folder / "state.pt"
        if digest(marker) != COMMITS[arm]:
            raise ValueError("Unexpected historical receipt")
        receipt = json.loads(marker.read_text())
        if receipt["step"] != step or digest(checkpoint) != receipt["state_sha256"]:
            raise ValueError("Original checkpoint checksum mismatch")
        original = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (
            original["step"] != step
            or original["run_id"] != receipt["identity"]["run_id"]
            or original["policy_sha256"] != receipt["policy_sha256"]
        ):
            raise ValueError("Wrong policy origin")
        payload = dict(policy=original["policy"], reference_sha256=original["reference_sha256"])
        verify_payload(payload, receipt, state_hash)
        out = target / folder.name
        out.mkdir(mode=0o700)
        file = out / "policy.pt"
        with file.open("xb") as stream:
            torch.save(payload, stream)
        restored = torch.load(file, map_location="cpu", weights_only=True)
        verify_payload(restored, receipt, state_hash)
        compare_bits(original["policy"], restored["policy"])
        print(
            json.dumps(
                dict(
                    arm=arm,
                    bytes=file.stat().st_size,
                    sha256=digest(file),
                    source_sha256=receipt["state_sha256"],
                    policy_sha256=receipt["policy_sha256"],
                    identical_tensors=len(restored["policy"]),
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    export(Path(sys.argv[1]), Path(sys.argv[2]))
