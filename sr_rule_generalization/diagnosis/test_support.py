from sr_rule_generalization.diagnosis.support import group


def compare(source, opposite, calc="correct", keep=1):
    row = dict(
        arm="M50",
        step=1,
        slot=1,
        side="X",
        input_key="k",
        variant="D",
        policy_keep=keep,
        direct_kept=int(source == "C" and keep),
        association_num=16,
        both_sources=int(source == "C"),
        J=[1] * 4 + [0] * 4,
        c=[1] * 4 + [0] * 4,
    )
    ok = dict(source="X", hit=1, J=1, calc="correct", pattern="TT", text="a", opposite=0, k=2)
    wrong = dict(
        source=source,
        hit=0,
        J=0,
        calc=calc,
        pattern="O" * opposite + "-" * (2 - opposite),
        text="b",
        opposite=opposite,
        k=2,
    )
    return group(row, [ok] * 4 + [wrong] * 4)


def test_complete_partial_and_unmatched_alternatives():
    assert compare("C", 2)["label"] == "direct"
    assert compare("OTHER", 1)["label"] == "partial"
    assert compare("OTHER", 0)["label"] == "other"
    assert compare("INVALID", 0, "no_operands")["label"] == "other"
    assert compare("C", 2, keep=0)["label"] == "inactive"


def test_arithmetic_does_not_change_native_signal():
    a, b = compare("C", 2), compare("C", 2, "wrong")
    assert a["clean"] == 1 and b["clean"] == 0
    assert a["direct"] == b["direct"] == 1
