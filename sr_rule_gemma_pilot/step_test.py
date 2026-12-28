"""In-memory CPU fixtures only, no model snapshot or generated responses."""

import math
from types import SimpleNamespace

import pytest
import torch

from sr_rule_gemma_pilot import step


def prompt():
    return dict(
        input_ids=torch.tensor([[0, 1, 2, 3]]),
        attention_mask=torch.tensor([[0, 1, 1, 1]]),
        mm_token_type_ids=torch.tensor([[0, 0, 1, 0]]),
        pixel_values=torch.ones(1, 4, 6),
        image_position_ids=torch.ones(1, 4, 2),
    )


def test_teacher_shift_and_real_eos():
    before = prompt()
    inputs, targets = step._inputs(before, [4, 5, 6], "cpu")
    assert targets.tolist() == [4, 5, 6]
    assert inputs["input_ids"].tolist() == [[0, 1, 2, 3, 4, 5]]
    assert inputs["position_ids"].tolist() == [[0, 0, 1, 2, 3, 4]]
    assert inputs["attention_mask"].tolist() == [[0, 1, 1, 1, 1, 1]]
    assert inputs["mm_token_type_ids"].tolist() == [[0, 0, 1, 0, 0, 0]]
    for k in ("image_position_ids", "pixel_values"):
        assert inputs[k].equal(before[k])
    assert all(t.equal(before[k]) for k, t in prompt().items())
    single, eos = step._inputs(before, [6], "cpu")
    assert single["input_ids"].equal(before["input_ids"])
    assert eos.tolist() == [6]
    before["attention_mask"][0, -1] = 0
    with pytest.raises(ValueError, match="padding"):
        step._inputs(before, [1], "cpu")


class Fixture(torch.nn.Module):
    """Deterministic test logits, with a trainable projection and frozen features."""

    def __init__(self):
        super().__init__()
        self.fixed = torch.nn.Parameter(torch.ones(1), requires_grad=False)
        self.proj = torch.nn.Module()
        self.proj.lora_B = torch.nn.ParameterDict({"weight": torch.nn.Parameter(torch.zeros(2))})

    def forward(self, input_ids, logits_to_keep, use_cache, **_):
        assert not use_cache
        x = input_ids[:, -logits_to_keep:].unsqueeze(-1)
        return SimpleNamespace(logits=x * self.proj.lora_B.weight)


def test_fork_exception_does_not_mutate_original():
    model = Fixture().eval()
    original = model.proj.lora_B.weight
    with pytest.raises(RuntimeError, match="interrupted"), step._fork(model):
        with torch.no_grad():
            model.proj.lora_B.weight.fill_(3)
        raise RuntimeError("interrupted")
    assert original is model.proj.lora_B.weight and original.eq(0).all()
    with step._fork(model):
        assert model.proj.lora_B.weight.eq(0).all()
        scores = step._forward(model, prompt(), [0, 1])
        scores.sum().backward()
        assert torch.allclose(model.proj.lora_B.weight.grad, torch.tensor([1.5, -1.5]))
    assert original.grad is None


def test_reject_other_stages(tmp_path):
    with pytest.raises(ValueError, match="Unknown task"):
        step._keys("MAIN2")
    assert step._keys("A") == [f"A.M50.01.{i:02}" for i in range(16)]
    backend = SimpleNamespace(out=tmp_path)
    (tmp_path / "ADAM_A.json").touch()
    with pytest.raises(ValueError, match="Uncommitted"):
        step.fork_one_step(backend, "A", [])


def _integration_fixture(tmp_path):
    locked = pytest.importorskip("locked")
    model = Fixture().eval()
    identity = {"model": locked.MODEL, "g0_sha256": "1" * 64, "protocol_sha256": "2" * 64}
    groups = []
    (tmp_path / "parts").mkdir()
    for d in list(locked.read(locked.DATA / "A_M50.jsonl"))[:16]:
        entries = []
        for i, seed in enumerate(d["draw_seeds"]):
            raw = dict(
                group_seed=d["group_seed"],
                draw_seed=seed,
                generation_status="COMPLETE",
                full_text="{}",
                finish_reason="balanced",
                completion_token_count=1,
                truncated=0,
            )
            score = dict(c_strict=0, json_valid=1, S=0, B=0, A=0, J_train=i % 2)
            entries.append(
                dict(
                    key=d["key"],
                    draw=i,
                    r=raw,
                    s=score,
                    model=locked.MODEL,
                    g0_sha256=identity["g0_sha256"],
                )
            )
        groups.append(dict(identity=identity, key=d["key"], items=entries))
        step.tx.write_json(tmp_path / "parts" / (d["key"] + ".json"), groups[-1])
    logp = torch.tensor(-math.log(2)).item()
    trace = dict(inputs=prompt(), ids=[[i % 2] for i in range(8)], logps=[[logp]] * 8)
    backend = SimpleNamespace(
        model=model,
        out=tmp_path,
        identity=lambda: identity,
        trace=lambda key: trace,
        check_trace=lambda key, g: None,
    )
    return backend, groups


def test_native_transaction(tmp_path, monkeypatch):
    pytest.importorskip("mm_core.training")
    backend, groups = _integration_fixture(tmp_path)
    weights = backend.model.proj.lora_B.weight
    with pytest.raises(ValueError, match="ordered M50"):
        step.audit_masks("A", list(reversed(groups)), tmp_path)
    result = step.fork_one_step(backend, "A", groups)
    assert weights is backend.model.proj.lora_B.weight and not weights.any()
    assert result["mask_test"] and result["checkpoint_reload"] and result["policy_changed"]
    assert len(step.tx.read_rows(tmp_path / "U_A" / "TRACES.jsonl")) == 128
    assert len(step.tx.read_rows(tmp_path / "U_A" / "MASKS.jsonl")) == 48
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *_: pytest.fail("duplicate update"))
    stage = step.tx.load_json(tmp_path / "ADAM_A.json")["stage"]
    (tmp_path / "U_A").rename(tmp_path / stage)
    assert step.fork_one_step(backend, "A", groups) == result
    assert step.fork_one_step(backend, "A", groups) == result
    step.check_update(backend, "A", {"checks": result})
    with (tmp_path / "U_A" / "state.pt").open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(ValueError, match="Corrupt"):
        step.check_update(backend, "A", {"checks": result})


def test_native_gate_holds_before_adam(tmp_path, monkeypatch):
    pytest.importorskip("mm_core.training")
    backend, groups = _integration_fixture(tmp_path)
    backend.trace("")["logps"][0][0] = -10.0
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *_: pytest.fail("unsafe Adam"))
    with pytest.raises(Exception, match="sampler/teacher numerical gate"):
        step.fork_one_step(backend, "A", groups)
    assert not (tmp_path / "ADAM_A.json").exists()
    assert not backend.model.proj.lora_B.weight.any()
