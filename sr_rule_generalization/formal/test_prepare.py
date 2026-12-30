"""CPU-only checks for the G4F formal manifest boundary."""

import hashlib
from types import SimpleNamespace

import pytest

from sr_rule_generalization.formal import prepare
from sr_rule_generalization.v4.test_cues import query


def need(ok, message):
    if not ok:
        raise ValueError(message)


def test_require_pins_before_loading_module(tmp_path):
    file = tmp_path / "module.py"
    file.write_text("raise RuntimeError()")
    with pytest.raises(ValueError, match="Unregistered"):
        prepare.checked_module(file, "0" * 64)


def test_preserve_task_and_streams():
    src = SimpleNamespace(need=need, prompt=lambda text: text, digest=repr)
    fields = dict(
        task="B",
        assistant_prefill="{",
        group_seed="17",
        draw_seeds=["1", "2"],
        old_input_id="source",
        private_case={"unchanged": True},
        image_sha256="unlabelled",
    )
    original = dict(fields, authority="C", prompt=query("chart"))
    target = prepare.transform(src, original, "labelled")
    allowed = {"old_input_id", "prompt", "image_sha256"}
    assert {k for k in original if original[k] != target[k]} == allowed
    assert original == dict(fields, authority="C", prompt=query("chart"))
    assert "G4F" in target["old_input_id"] and "labelled" in target["old_input_id"]
    assert '"series":"Beta"' in target["prompt"]
    with pytest.raises(ValueError, match="cue mismatch"):
        prepare.transform(src, dict(original, authority="X"), "labelled")
    with pytest.raises(ValueError, match="scope"):
        prepare.transform(src, dict(original, task="A"), "labelled")


def test_first_batch_reference_image(tmp_path):
    src = SimpleNamespace(
        need=need, prompt=lambda text: text, digest=repr, labelled=lambda _world: b"new"
    )
    original = dict(
        task="B",
        assistant_prefill="{",
        key="B.M50.01.00",
        step=1,
        authority="X",
        private_case={"task": {"world": {}}},
        group_seed="9",
        draw_seeds=["8"],
        old_input_id="old",
        prompt=query("report"),
        image_sha256="unlabelled",
    )
    target = prepare.transform(src, original, hashlib.sha256(b"new").hexdigest())
    record = dict(
        model_input=dict(image_sha256="wrong"),
        prompt=target["prompt"],
        old_input_id=target["old_input_id"],
        group_seed=9,
        draw_seed=8,
    )

    def records():
        return [dict(key=f"B.M50.01.{i:02}", draw=0, r=record) for i in range(16)]

    with pytest.raises(ValueError, match="first batch drift"):
        next(prepare.targets(src, [original], tmp_path / "drift", records()))
    record["model_input"]["image_sha256"] = target["image_sha256"]
    assert next(prepare.targets(src, [original], tmp_path / "real", records())) == target
    with pytest.raises(ValueError, match=r"first batch$"):
        next(prepare.targets(src, [original], tmp_path / "missing", records()[:-1]))
