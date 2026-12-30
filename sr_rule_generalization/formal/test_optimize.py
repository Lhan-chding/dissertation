"""Tiny CPU-only LoRA fixtures. No experiment assets or model responses."""

import math
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
from sr_rule_generalization.formal import optimize as o  # noqa: E402


def _batch(arm, n, policy="g0", reference="g0"):
    groups, masks, metadata, traces = [], [], {}, {}
    for slot, cell in enumerate(["CD", "XD"] * 6 + ["CE", "XE"] * 2):
        key = f"B.M50.{n:02}.{slot:02}"
        side, variant = cell
        masks.append(
            dict(
                arm=arm,
                step=n,
                slot=slot,
                key=f"B.{arm}.{n:02}.{slot:02}",
                input_key=key,
                authority=side,
                variant=variant,
                kl_keep=1,
                denominator=128,
                policy_keep=int(arm == "M50" or side == "X"),
            )
        )
        metadata[key] = dict(
            key=key,
            root_id=f"root{slot}",
            authority=side,
            variant=variant,
            group_seed="99",
            draw_seeds=list(map(str, range(8))),
        )
        logp = torch.tensor(-math.log(2)).item()
        items = []
        for i in range(8):
            r = dict(
                policy_sha256=policy,
                reference_sha256=reference,
                draw_seed=i,
                group_seed=99,
                group_size=8,
                group_row_index=i,
                generation_status="COMPLETE",
                technical_validation_errors=[],
                tokens=[i % 2],
                sampler_logprobs=[logp],
                completion_token_count=1,
                finish_reason="balanced",
            )
            items.append(dict(key=key, draw=i, s=dict(c_strict=i % 2, J_train=i % 2), r=r))
        groups.append(dict(key=key, items=items))
        traces[key] = dict(
            inputs=dict(
                input_ids=torch.tensor([[1]]),
                attention_mask=torch.tensor([[1]]),
                mm_token_type_ids=torch.tensor([[0]]),
                pixel_values=torch.ones(1, 4, 6),
                image_position_ids=torch.ones(1, 4, 2),
            ),
            ids=[r["r"]["tokens"] for r in items],
            logps=[r["r"]["sampler_logprobs"] for r in items],
        )
    return groups, masks, metadata, traces


@pytest.mark.parametrize("arm", o.ARMS)
def test_feedback(arm):
    groups, masks, meta, _ = _batch(arm, 12)
    for i, (g, m) in enumerate(zip(groups, masks, strict=True)):
        args = (arm, 12, i, g, m, meta[g["key"]])
        checked = o._group(*args, lambda _: [-1.0, 1.0] * 4)
        assert checked["kl_keep"] == 1 and checked["A_raw"] == [-1.0, 1.0] * 4
        assert checked["A_used"] == ([-1.0, 1.0] * 4 if arm == "M50" or i % 2 else [0.0] * 8)
        with pytest.raises(ValueError, match="credit"):
            o._group(*args, lambda _: [0.0] * 8)
        m["policy_keep"] = 1 - m["policy_keep"]
        with pytest.raises(ValueError, match="mask"):
            o._group(*args, lambda _: [-1.0, 1.0] * 4)


def test_reject_stale_actor():
    groups, _, meta, traces = _batch("M50", 3)
    engine = SimpleNamespace(meta=meta, trace=traces.__getitem__)
    with pytest.raises(ValueError, match="Unmatched rollout"):
        list(o._rows(engine, groups, [dict(root_id="r", slot=i) for i in range(16)], "new", "g0"))


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fixed = torch.nn.Parameter(torch.ones(1), requires_grad=False)
        self.proj = torch.nn.Module()
        self.proj.lora_B = torch.nn.ParameterDict({"weight": torch.nn.Parameter(torch.zeros(2))})

    def forward(self, input_ids, logits_to_keep, **_):
        return SimpleNamespace(
            logits=input_ids[:, -logits_to_keep:].unsqueeze(-1) * self.proj.lora_B.weight
        )


def test_native_restart(tmp_path, monkeypatch):
    ops = pytest.importorskip("mm_core.training")
    arm = "MZERO_C"

    def start():
        model = Tiny().eval()
        e = SimpleNamespace(model=model, adapter_hash=ops.state_hash(ops.trainable_state(model)))
        return o.Trainer(e, tmp_path, arm, {"fixture": "cpu"})

    def run(t, n):
        groups, masks, t.engine.meta, traces = _batch(arm, n, t.policy, t.reference_hash)
        t.engine.trace = traces.__getitem__
        t.advance(n, groups, masks)

    trainer = start()
    run(trainer, 1)
    assert trainer.policy != trainer.reference_hash
    resumed = start()
    assert resumed.policy == trainer.policy and resumed.completed == 1
    with pytest.raises(ValueError, match="next"):
        run(resumed, 1)
    run(resumed, 2)
    d = tmp_path / "steps"
    traces = o.tx.read_rows(d / "02/TRACES.jsonl")
    assert len(traces) == 128 and traces[0]["kl"] > 0 and traces[0]["native"] == 0
    assert traces[0]["reference_logprobs"] == traces[0]["sampler_logprobs"]
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *_: pytest.fail("duplicate update"))
    name = o.tx.load_json(d / "ADAM_02.json")["stage"]
    (d / "02").rename(d / name)
    assert start().completed == 2 and (d / "02/COMMIT.json").exists()
    (d / "02/COMMIT.json").unlink()
    with pytest.raises(ValueError, match="Uncommitted"):
        start()
