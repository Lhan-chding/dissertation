import pytest

from sr_rule_generalization.online.readout import canonical, validate_credit
from sr_rule_generalization.online.views import mixed_ids, near

PROMPT = "REPORT BETA: []\nquery\nsources\nrule\nformat\n{}\nActive source for every field: REPORT"


def test_view():
    moved = near(PROMPT)
    assert moved.splitlines() == [
        *PROMPT.splitlines()[1:-1],
        PROMPT.splitlines()[0],
        PROMPT.splitlines()[-1],
    ]
    with pytest.raises(ValueError):
        near(moved)
    base = dict(prompt=PROMPT, prompt_tensor_hash="a", prompt_token_count=2)
    raw = dict(
        prompt=moved,
        prompt_tensor_hash="b",
        prompt_token_count=2,
        view=1,
        input_routing=dict(input_tensor_hash="b"),
        model_input=dict(prompt=moved),
    )
    item = dict(key="t", draw=7, r=raw)
    view = dict(key="t", hashes=["a", "b"], alternate_ids=[[1, 2]])
    assert canonical(item, base, view)["r"]["prompt"] == PROMPT
    assert item["r"]["model_input"]["prompt"] == moved
    with pytest.raises(ValueError):
        canonical(dict(item, draw=0), base, view)
    with pytest.raises(ValueError):
        canonical(item, base, dict(view, hashes=["a", "a"]))


def test_batch():
    torch = pytest.importorskip("torch")
    ids = torch.tensor([[1, 2]]).expand(8, 2)
    alt = torch.tensor([[2, 1]])
    assert mixed_ids(ids, alt).tolist() == [[1, 2], [2, 1]] * 4
    assert ids.tolist() == [[1, 2]] * 8
    with pytest.raises(ValueError):
        mixed_ids(ids[:1], alt)
    with pytest.raises(ValueError):
        mixed_ids(ids, ids[:1])


@pytest.mark.parametrize("arm,keep", [("M50", 1), ("MZERO_C", 0)])
def test_credit(arm, keep):
    raw = [-1.0, 1.0] * 4
    g = dict(
        arm=arm,
        side="C",
        policy_keep=keep,
        kl_keep=1,
        J=[0, 1] * 4,
        A_raw=raw,
        A_used=[v * keep for v in raw],
    )
    validate_credit(g, arm)
    with pytest.raises(ValueError):
        validate_credit(dict(g, kl_keep=0), arm)
    with pytest.raises(ValueError):
        validate_credit(dict(g, A_used=[v * (1 - keep) for v in raw]), arm)
    validate_credit(dict(g, J=[1] * 8, A_raw=[0] * 8, A_used=[0] * 8), arm)


def test_overlap():
    from sr_rule_generalization.online.mechanism import overlap

    j = [0, 1] * 4
    a = overlap("X", j, j, ["C", "X"] * 4)
    assert a["cross_only"] == 1 and a["within_original"] == 0
    j = [0, 1, 1, 1] * 2
    b = overlap("X", j, j, ["C", "X", "X", "X"] * 2)
    assert b["cross_only"] == 0 and b["within_original"] == 1
