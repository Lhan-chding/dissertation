"""Synthetic public schema tests only. No experiment data or GPU dependencies."""

import json

import pytest

from sr_rule_generalization.formal import readout as r


def fixture(i=0, source="C", answer=7):
    plan = dict(
        model="google/gemma-4-E2B-it",
        task="B",
        train_seed="2026120711",
        parent="g0",
        g0_sha256=r.G0,
    )
    slot = dict(
        key="k", authority="C", root_id="root", stratum="k2_sum", draw=i, draw_seed=str(700 + i)
    )
    schema = dict(selected=["A", "B"], aggregate="sum")
    prompt = json.dumps(schema) + "\nactive"
    t = dict(
        slot,
        block="MAIN2",
        assistant_prefill="{",
        prompt=prompt,
        image_sha256="image",
        seeds=["700", "701"],
        private_case={"task": {"query": {"aggregate": "sum"}}},
    )
    body = dict(
        bindings=[dict(category="A", operand=3), dict(category="B", operand=4)],
        aggregate="sum",
        answer=answer,
    )
    hit = int(source == "C")
    valid = int(source != "INVALID")
    score = int(hit and answer == 7)
    s = dict(
        S=valid,
        B=hit,
        A=score,
        c_strict=hit,
        c_known=bool(valid),
        J_train=score,
        J_eval=score,
        json_valid=valid,
        certificate_sufficient=hit,
        source=source,
        answer_denominator=1,
    )
    raw = dict(
        group_row_index=0,
        group_size=1,
        group_seed=700 + i,
        draw_seed=700 + i,
        policy_sha256=r.REFERENCE,
        reference_sha256=r.REFERENCE,
        adapter_identity=r.REFERENCE,
        prompt=prompt,
        model_input=dict(image_sha256="image", prompt=prompt),
        assistant_prefill="{",
        sampling_parameters=r.SAMPLING,
        full_text=json.dumps(body) if valid else "{",
        generation_status="COMPLETE",
        technical_validation_errors=[],
        truncated=False,
        job_id="test",
    )
    return dict(key="k", draw=i, model=plan["model"], g0_sha256=r.G0, r=raw, s=s), t, slot, plan


def test_preserve_unknown_and_unparsable():
    item, t, slot, p = fixture(1, source="INVALID")
    item["s"].update(S=None, B=None)
    row = r.evaluation(item, t, slot, p, "START", r.REFERENCE)
    assert row["json_valid"] == row["target"] == row["known"] == row["z"] == row["sba"] == 0
    assert row["calc"] == "no_operands"


def test_gain_at_fixed_operands_is_not_source_switch():
    pre, post, other = [
        r.evaluation(*fixture(source=source, answer=ans), "START", r.REFERENCE)
        for source, ans in (("C", 8), ("C", 7), ("X", 7))
    ]
    assert pre["target"] == 1 and pre["sba"] == 0
    contrast = r.paired([post], [pre])
    assert contrast["J_eval_gain"] == contrast["same_operands_calc_gain"] == 1
    assert contrast["source_switch"] == contrast["target_gain"] == 0
    assert r.paired([post], [other])["switch_gain"] == 1


@pytest.mark.parametrize(
    "field",
    ["draw_seed", "reference_sha256", "policy_sha256", "group_seed", "generation_status", "prompt"],
)
def test_reject_eval_drift(field):
    item, t, slot, p = fixture(1)
    item["r"][field] = "drift"
    with pytest.raises(ValueError):
        r.evaluation(item, t, slot, p, "START", r.REFERENCE)


def test_masked_source_signal_and_trace_alignment():
    items, traces = [], []
    for i in range(8):
        item, t, _, _ = fixture(i, source="X" if i % 2 else "C")
        item["r"].update(
            group_size=8,
            group_row_index=i,
            group_seed=5,
            tokens=[i],
            sampler_logprobs=[-1.0],
            finish_reason="balanced",
        )
        items.append(item)
        traces.append(
            dict(
                slot=2,
                row_id=f"k.{i}",
                draw=i,
                tokens=[i],
                sampler_logprobs=[-1.0],
                finish_reason="balanced",
                advantage_fp32=0.0,
                native=0.0,
            )
        )
    t.update(
        block="TRAIN",
        variant="D",
        group_seed="5",
        step=1,
        slot=2,
        draw_seeds=[str(700 + i) for i in range(8)],
    )
    g = dict(
        input_key="k",
        side="C",
        root_id="root",
        step=1,
        slot=2,
        variant="D",
        policy_keep=0,
        J=[1, 0] * 4,
        c=[1, 0] * 4,
        A_used=[0.0] * 8,
    )
    result = r.check_group(g, items, traces, t, r.REFERENCE)
    assert result["direct_raw"] == 1 and result["direct_kept"] == 0
    traces[5]["native"] = 0.5
    with pytest.raises(ValueError, match="gradient source"):
        r.check_group(g, items, traces, t, r.REFERENCE)


def test_reject_wrong_evaluation_shard(tmp_path):
    folder = tmp_path / "START0"
    folder.mkdir()
    file = folder / "eval.jsonl"
    file.write_text('{"key":"k","draw":1}\n')
    signature = dict(arm="START", policy=r.REFERENCE, n=1, records=r.sha(file), identity={})
    (folder / "done.json").write_text(json.dumps(signature))
    slots = [dict(key="k", draw=i) for i in range(2)]
    with pytest.raises(ValueError, match="evaluation shard"):
        r.eval_ledger(tmp_path, "START", slots, r.REFERENCE, {}, {})
