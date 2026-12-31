import pytest
import torch

from sr_rule_generalization.explore.loss import direction, layout, objective, project


def test_complete():
    for mixed in (True, False):
        assert {p for g in layout(mixed) for p in g} == {(s, i) for i in range(8) for s in "NV"}
        assert all([i for s, i in g] == list(range(8)) for g in layout(mixed))
        assert all(len({s for s, i in g}) == 1 + int(mixed) for g in layout(mixed))


def test_credit():
    z = torch.zeros(2, dtype=torch.double, requires_grad=True)
    groups = [([0, 1] * 4, [0, 1] * 4)] * 2
    loss = objective(z, groups, 1)
    assert float(loss.detach()) == pytest.approx(0.0)
    assert torch.autograd.grad(loss, z)[0].tolist() == pytest.approx([1 / 32, -1 / 32])
    assert torch.autograd.grad(objective(z, groups, 0), z)[0].abs().max() < 1e-10
    perturbed = z + torch.tensor([0.0, 1.0])
    assert objective(perturbed, groups, 0) > 0
    assert objective(perturbed, groups, 1) < 0
    assert torch.allclose(objective(perturbed, groups, 1), objective(perturbed + 24, groups, 1))
    with pytest.raises(ValueError):
        objective(z, [([0] * 8, [2] * 8)] * 2, 1)


def test_projection():
    start = [torch.zeros(2)]
    h = [torch.tensor([1.0, 0.0])]
    params = [torch.tensor([2.0, 3.0])]
    d = project(params, start, h, h, h)
    assert d["triggered"] and d["actual"] == 0 and params[0].tolist() == [0, 3]
    params = [torch.tensor([-2.0, 3.0])]
    assert not project(params, start, h, h, h)["triggered"]
    assert params[0].tolist() == [-2, 3]
    assert float(direction(params[0], dict(N=[0] * 8, V=[1] * 8))) == -5 / 16


def test_order():
    from sr_rule_generalization.explore.selection import choose

    assert choose(dict(V=False, V40=True, V65=True)) == "V40"
    assert choose(dict(V=False, V40=False, V65=True)) == "V65"
    with pytest.raises(ValueError):
        choose(dict(V=False, V40=False, V65=False))


def test_crossing_is_strict():
    from sr_rule_generalization.explore.diagnostics import crossings, margins

    values = margins([[2.0, 1.0], [-1.0, 0.0]] * 32, 0)
    assert crossings(values, values) == 32
    assert crossings([(1.5, 0.0)] * 32, values) == 0
    assert crossings(values, [(0.0, -6.0)] * 32) == 0
