import pytest

from sr_rule_generalization.repair24.report import compare, dev_summary, main_panel


def answer(i, side, draw):
    ok = int(side == "C" or draw == 1)
    return dict(
        key=f"{i}-{side}",
        draw=draw,
        r=dict(
            prompt_tensor_hash=str(i),
            model_snapshot="g",
            sampling_parameters={},
            draw_seed=draw,
            group_seed=1,
            policy_sha256="p",
            generation_status="COMPLETE",
            technical_validation_errors=[],
        ),
        s=dict(c_strict=ok, S=ok, B=ok, A=ok, json_valid=ok, c_known=ok),
    )


def test_dev():
    answers = [answer(i, s, int(i < 16)) for i in range(32) for s in "CX"]
    values = dev_summary(answers, [[1, 2], [-1, -2]] * 32)
    assert (values["C"], values["X"], values["both"], values["invalid"]) == (32, 16, 16, 16)
    assert (values["crossing"], values["gap"]) == (32, 2)
    with pytest.raises(ValueError):
        dev_summary(answers[:-1], [[1, 2]] * 64)


def test_paired_alignment():
    slots = []
    data = []
    for i in range(128):
        for side in "CX":
            for j in range(2):
                a = answer(i, side, j)
                data.append(a)
                slots.append(
                    dict(
                        key=a["key"],
                        draw=j,
                        authority=side,
                        draw_seed=str(j),
                        stratum=i // 32,
                        root_id=i,
                    )
                )
    proof = {}
    panel = main_panel(data, slots, "p", proof)
    assert len(panel) == 128 and all(x["Q_ind"] == 0.5 and x["unknown"] == 1 for x in panel)
    with pytest.raises(ValueError):
        main_panel([*data[:-1], data[0]], slots, "p", proof)
    data[1]["r"]["prompt_tensor_hash"] = "changed"
    with pytest.raises(ValueError):
        main_panel(data, slots, "p", proof)


def test_stratified_difference():
    d = compare([0.25] * 128, [0.5] * 128, [i // 32 for i in range(128)])
    assert d["better"] == 0 and d["worse"] == 128
    assert d["delta_pp"] == d["lo_pp"] == d["hi_pp"] == -25
