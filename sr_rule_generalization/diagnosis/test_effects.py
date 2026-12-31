import pytest

from sr_rule_generalization.diagnosis.effects import contrast, expected, metrics


def test_common_bias_is_not_a_gap():
    original = [[0.0, 0.0]] * 64
    result = contrast([[3.0, 1.0]] * 64, original, 0)
    assert result["gap"] == result["both"] == 0
    assert result["bias"] == result["chart"] == -result["report"] == 3


def test_direction_and_coverage():
    a = [[2.0, 3.0], [-1.0, -3.0]] * 32
    b = [[2.0, 3.0], [1.0, 3.0]] * 32
    diff = contrast(a, b, 1)
    assert diff["gap"] == diff["report"] == 6
    assert diff["both"] == diff["pos_roots"] == 32
    with pytest.raises(ValueError, match="probe panel"):
        metrics(a[:-2], 1)
    with pytest.raises(ValueError, match="probe panel"):
        metrics([[float("nan"), 0.0]] * 64, 1)


def test_active_branches_only():
    gs = [
        dict(active="1", side="C", direct="1", slot="3"),
        dict(active="0", side="X", direct="0", slot="4"),
    ]
    assert expected(gs) == {"C", "full", "drop3", "boost3"}


def test_counterfactual_keeps_all_kl_and_unmasked_rows():
    from sr_rule_generalization.diagnosis.ablate_readout import verify_replay

    a = [dict(row_id=f"key{i // 8}.{i % 8}", kl=1, advantage_fp32=1, native=1) for i in range(128)]
    b = [dict(x, advantage_fp32=0, native=0) if i < 8 else x.copy() for i, x in enumerate(a)]
    verify_replay(a, b, "key0")
    for i, k in [(0, "kl"), (9, "native")]:
        wrong = [r.copy() for r in b]
        wrong[i][k] = 0
        with pytest.raises(ValueError, match="trace drift"):
            verify_replay(a, wrong, "key0")
