import pytest

from sr_rule_generalization.diagnosis.qwen import evaluate, signal


def test_direct_and_arithmetic_are_distinct():
    good = [1] * 4 + [0] * 4
    src = ["C"] * 4 + ["X"] * 4
    result = signal("C", "D", 1, good, good, src, good)
    assert result["direct_kept"] == 1
    assert result["direct_both_calc_correct"] == 0
    result = signal("C", "D", 1, good, good, src, [1] * 8)
    assert result["direct_both_calc_correct"] == 1
    masked = signal("C", "D", 0, good, good, src, [1] * 8)
    assert masked["direct_raw"] == 1
    assert masked["direct_kept"] == masked["active"] == masked["positive"] == 0


def test_positive_association_without_opposite_binding():
    good = [1] * 7 + [0]
    result = signal("X", "D", 1, good, good, ["X"] * 7 + ["INVALID"], good)
    assert result["active"] == result["positive"] == 1
    assert result["direct_raw"] == result["both_sources"] == 0


def test_mixed_reward_and_both_sources_require_positive_association():
    src = ["X"] * 4 + ["C"] * 4
    j = [1, 0] * 4
    result = signal("X", "D", 1, j, [1] * 4 + [0] * 4, src, [1] * 8)
    assert result["active"] == result["both_sources"] == 1
    assert result["positive"] == result["direct_raw"] == 0
    assert result["rewarded_misses"] == 2


def test_equal_values_are_ineligible_for_direct_contrast():
    j = [0] * 7 + [1]
    result = signal("C", "E", 1, j, [1] * 8, ["equivalent"] * 8, [1] * 8)
    assert result["active"] == 1 and result["direct_raw"] == 0
    with pytest.raises(ValueError, match="G8"):
        signal("C", "D", 1, j[:-1], j, ["C"] * 8, [1] * 8)


def test_q_ind_uses_independent_draws_within_each_root():
    draws = {
        (root, side, i): dict(target=t)
        for root, pair in enumerate([([1, 0], [0, 1]), ([0, 0], [0, 0])])
        for side, values in zip("CX", pair, strict=True)
        for i, t in enumerate(values)
    }
    assert evaluate(draws, 2, 2) == dict(pC=0.25, pX=0.25, Q_ind=0.125, Q_pair=0)
    draws.pop((1, "X", 1))
    with pytest.raises(ValueError, match="panel size"):
        evaluate(draws, 2, 2)
