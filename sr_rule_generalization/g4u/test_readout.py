"""Small local checks with public, synthetic records. No model or private inputs."""

import json

import pytest

from sr_rule_generalization.g4u.readout import PAIRED, arithmetic, contrast, summary


def obj(answer="7/2"):
    return dict(
        bindings=[dict(category="B", operand=3), dict(category="A", operand="4")],
        aggregate="mean",
        answer=answer,
    )


def item(source, answer, key="B.DEV.0001"):
    schema = dict(selected=["A", "B"], aggregate="mean")
    raw = dict.fromkeys(PAIRED, "fixed")
    raw.update(
        model_input=dict(image_sha256="same"),
        prompt=json.dumps(schema) + "\nActive source for every field: REPORT",
        full_text=json.dumps(obj(answer)),
        generation_status="COMPLETE",
        truncated=False,
        technical_validation_errors=[],
        adapter_identity="fixed",
        policy_sha256="fixed",
    )
    hit = int(source == "X")
    reward = int(hit and answer == "7/2")
    score = dict(
        source=source,
        c_strict=hit,
        c_known=True,
        version=1,
        json_valid=1,
        J_train=reward,
        J_eval=reward,
    )
    return dict(key=key, draw=0, model="gemma", g0_sha256="g0", r=raw, s=score)


def test_exact_arithmetic():
    for text, expected in [
        ("7/2", "correct"),
        ("3.5", "correct"),
        ("3", "wrong"),
        ("'7/2'", "unreadable_answer"),
        ("7/0", "unreadable_answer"),
    ]:
        assert arithmetic(obj(text), ["A", "B"], "mean") == ("4|3", expected)
    assert arithmetic(obj(), ["A", "B"], "sum") == ("4|3", "wrong_operation")
    dup = obj()
    dup["bindings"][0]["category"] = "A"
    assert arithmetic(dup, ["A", "B"], "mean") == (None, "no_operands")


def test_arithmetic_gain_does_not_imply_switch():
    x, y = item("X", "4"), item("X", "7/2")
    s = summary([contrast(x, y, {})])
    assert s["J_gain"] == s["same_operands_calc_gain"] == s["stable_c_J_gain"] == 1
    assert s["c_gain"] == s["switch"] == 0
    s = summary([contrast(y, x, {})])
    assert s["same_operands_calc_loss"] == 1
    s = summary([contrast(item("X", "'7/2'"), y, {})])
    assert s["same_operands_calc_gain"] == s["same_operands_evaluable"] == 0


def test_only_pure_source_exchange_is_a_switch():
    pre = item("C", "7/2")
    post = item("X", "3")
    target = obj("3")
    target["bindings"][0]["operand"] = 2
    post["r"]["full_text"] = json.dumps(target)
    post["s"].update(J_train=1, J_eval=1)
    s = summary([contrast(pre, post, {}), contrast(item("OTHER", "7/2"), post, {})])
    assert s["c_gain"] == 2
    assert s["switch_gain"] == 1 and s["J_gain"] == 2
    assert s["switch_loss"] == s["same_operands"] == 0


def test_invalid_remains_in_denominator():
    invalid = item("INVALID", "")
    invalid["r"]["full_text"] = "{"
    invalid["s"].update(c_known=False, json_valid=0)
    s = summary([contrast(invalid, invalid, {})])
    assert s["n"] == s["pre_calc_no_operands"] == 1
    assert s["same_operands"] == s["pre_known"] == s["post_c"] == 0


@pytest.mark.parametrize("field", ["group_seed", "draw_seed", "sampling_parameters", "model_input"])
def test_pairing_rejects_drift(field):
    x, y = item("X", "4"), item("X", "7/2")
    y["r"][field] = "different"
    with pytest.raises(ValueError, match="unpaired"):
        contrast(x, y, {})
