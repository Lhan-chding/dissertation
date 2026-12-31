"""Retain the component outside the gradient span and test the realized losses."""

import math

import torch

if __package__:
    from .objective import constrain, dot
else:
    from objective import constrain, dot


@torch.no_grad()
def guard(params, start, gc, gx, before, evaluate):
    info = constrain(params, start, gc, gx, False)
    nc, nx = info["c_norm"], info["x_norm"]
    rho = info["cosine"]
    raw = [p - q for p, q in zip(params, start, strict=True)]
    d = [r.clone() for r in raw]
    if rho is not None and rho < 0:
        if rho <= -1 + 1e-10:
            d = [torch.zeros_like(r) for r in raw]
        else:
            u, v = info["raw_c"] / nc, info["raw_x"] / nx
            a = (u - rho * v) / (1 - rho * rho)
            b = (v - rho * u) / (1 - rho * rho)
            strength = math.sqrt(max(0.0, a * u + b * v) / (2 + 2 * rho))
            torch._foreach_add_(d, gc, alpha=-(a + strength) / nc)
            torch._foreach_add_(d, gx, alpha=-(b + strength) / nx)
    trials = []
    for factor in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.0):
        for p, q, r in zip(params, start, d, strict=True):
            p.copy_(q).add_(r, alpha=factor)
        values, loss = evaluate()
        trials.append(dict(factor=factor, loss=loss))
        if all(loss[s] <= before[s] for s in "CX"):
            break
    else:
        raise ValueError("nonreproducible zero move")
    actual = [p - q for p, q in zip(params, start, strict=True)]
    diff = [x - y for x, y in zip(actual, raw, strict=True)]
    change = math.sqrt(dot(diff, diff))
    info.update(
        adjustment=change,
        post_c=dot(gc, actual),
        post_x=dot(gx, actual),
        actual_norm=math.sqrt(dot(actual, actual)),
        triggered=change > 0,
        factor=factor,
        trials=trials,
    )
    return info, values
