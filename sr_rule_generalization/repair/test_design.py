import json

import pytest
import torch

from sr_rule_generalization.repair.design import direct, layout, proposal
from sr_rule_generalization.repair.objective import constrain, objective


def test_layout():
    for mixed in (False, True):
        a, b = layout(mixed)
        assert len(set(a + b)) == 16
        assert all([i for _, i in g] == list(range(8)) for g in (a, b))
        assert sum(s == "C" for s, _ in a) == (4 if mixed else 8)


def test_template():
    schema = json.dumps(dict(evidence=[dict(series="Beta")] * 2))
    source = (
        "REPORT BETA: []\nquery\nrules\ninstructions\noutput\n"
        + schema
        + "\nActive source for every field: CHART"
    )
    for side in "CX":
        assert proposal(source, side).splitlines()[3] == schema
    with pytest.raises(ValueError):
        proposal("private", "X")


def test_direct():
    records = [dict(J_train=1, c_strict=1, source="C")] * 4 + [
        dict(J_train=0, c_strict=0, source="X")
    ] * 4
    assert direct("C", "D", records)
    assert not direct("X", "D", records)
    assert not direct("C", "E", records)


def test_all_pairs():
    s = torch.tensor([1.0, 3.0, 4.0], requires_grad=True)
    ids = [1, 1, 2, 1, 0, 0, 0, 2]
    rewards = [int(i > 0) for i in ids]
    a, n = objective(s, [(ids, rewards), (ids, [0] * 8)])
    b = (
        torch.stack(
            [
                torch.nn.functional.softplus(0.1 * (s[j] - s[i]))
                for i in ids
                for j in ids
                if i > 0 and j == 0
            ]
        ).mean()
        / 32
    )
    assert n == 15
    assert torch.allclose(a, b)
    assert torch.allclose(torch.autograd.grad(a, s)[0], torch.autograd.grad(b, s)[0])


@pytest.mark.parametrize(
    ("x", "y", "move", "expect"),
    [
        ([1, 0], [-1, 0], [1, 2], [0, 2]),
        ([1, 0], [0, 1], [1, 2], [0, 0]),
        ([1, 0], [0, 1], [-1, -2], [-1, -2]),
        ([1, 0], [0, 0], [1, -2], [0, -2]),
        ([1, 0], [-1, 1], [1, 1], [0, 0]),
        ([1, 0], [1, 1], [1, -2], [0, -2]),
        ([1, 0], [1, 0], [-1, 2], [-1, 2]),
    ],
)
def test_projection(x, y, move, expect):
    p = torch.tensor(move, dtype=torch.float32)
    c, r = [torch.tensor(v, dtype=torch.float32) for v in (x, y)]
    constrain([p], [torch.zeros_like(p)], [c], [r], False)
    assert p.tolist() == move
    constrain([p], [torch.zeros_like(p)], [c], [r], True)
    assert p.tolist() == pytest.approx(expect, abs=1e-6)


def test_guard_equal_projection_and_realized_loss():
    from sr_rule_generalization.repair.guard import guard

    p = torch.tensor([1.0, -1.0, 1.0])
    c = torch.tensor([1.0, 0.0, 0.0])
    x = torch.tensor([-0.6, 0.8, 0.0])

    def evaluate():
        return p.clone(), dict(C=float(c @ p + p.square().sum() / 3), X=float(x @ p))

    info, out = guard([p], [torch.zeros_like(p)], [c], [x], dict(C=0.0, X=0.0), evaluate)
    assert 0 < info["factor"] < 1
    assert info["post_c"] == pytest.approx(info["post_x"], abs=1.0e-6)
    assert out[2].item() == info["factor"]
    assert evaluate()[1]["C"] <= 0


def test_guard_rejects_increasing_displacement():
    from sr_rule_generalization.repair.guard import guard

    p = torch.tensor([1.0])
    info, _ = guard(
        [p],
        [torch.zeros_like(p)],
        [p.clone()],
        [p.clone()],
        dict(C=0.0, X=0.0),
        lambda: (None, dict(C=float(p.item()), X=float(p.item()))),
    )
    assert info["factor"] == info["actual_norm"] == 0 and len(info["trials"]) == 7
