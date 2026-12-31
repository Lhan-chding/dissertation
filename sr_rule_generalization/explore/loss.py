"""Candidate-set policy objective and a label-free common direction."""

import math

import torch


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def layout(mixed):
    return [[("NV"[b ^ (i % 2 if mixed else 0)], i) for i in range(8)] for b in range(2)]


def objective(z, groups, keep):
    need(len(groups) == 2 and keep in (0, 1), "pair")
    loss = z.sum() * 0
    for ids, j in groups:
        need(len(ids) == len(j) == 8 and set(j) <= {0, 1}, "G8 rewards")
        p = sum(j) / 8
        sd = math.sqrt(p * (1 - p))
        a = z.new_tensor([(v - p) / sd if sd else 0 for v in j])
        logp = z[ids].log_softmax(0)
        loss = loss + (logp.exp() * (0.02 * (logp + math.log(8)) - keep * a)).sum() / 32
    need(bool(loss.isfinite()), "objective")
    return loss


def direction(z, slots):
    return (z[slots["N"]].mean() - z[slots["V"]].mean()) / 16


def dot(a, b):
    return float(
        torch.stack([(u.double() * v.double()).sum() for u, v in zip(a, b, strict=True)]).sum()
    )


@torch.no_grad()
def project(ps, start, c, x, h):
    delta = [p - a for p, a in zip(ps, start, strict=True)]
    cn, xn = dot(c, c), dot(x, x)
    rho = dot(c, x) / math.sqrt(cn * xn) if cn * xn else None
    norm = dot(h, h) if h else 0.0
    before = dot(delta, h) if h else None
    active = bool(norm and before > 0)
    if active:
        torch._foreach_add_(ps, h, alpha=-before / norm)
    actual = [p - a for p, a in zip(ps, start, strict=True)]
    after = dot(actual, h) if h else None
    need(not active or abs(after) < 1e-5 * (1 + abs(before)), "projection residual")
    return dict(
        cosine=rho,
        triggered=active,
        proposal=before,
        actual=after,
        raw_norm=math.sqrt(dot(delta, delta)),
        step_norm=math.sqrt(dot(actual, actual)),
        c_direction=dot(c, actual),
        x_direction=dot(x, actual),
    )
