"""Compare all terminal wins and losses, and constrain the actual AdamW step."""

import math

import torch

if __package__:
    from .design import correction, need
else:
    from design import correction, need


def objective(scores, groups):
    # scores contains one log ratio per distinct completion of a single question.
    # Repeated indices represent all occurrences. Never average away multiplicities.
    result = scores.sum() * 0
    count = 0
    for ids, rewards in groups:
        need(len(ids) == len(rewards) == 8 and set(rewards) <= {0, 1}, "native G8 labels")
        pos = [i for i, j in zip(ids, rewards, strict=True) if j]
        neg = [i for i, j in zip(ids, rewards, strict=True) if not j]
        count += len(pos) * len(neg)
        if pos and neg:
            result = (
                result
                + torch.nn.functional.softplus(
                    0.1 * (scores[neg][None, :] - scores[pos][:, None])
                ).mean()
                / 32
            )
    need(bool(result.isfinite()), "DPO finite")
    return result, count


def dot(left, right):
    return float(
        torch.stack(
            [(a.double() * b.double()).sum() for a, b in zip(left, right, strict=True)]
        ).sum()
    )


@torch.no_grad()
def constrain(params, start, gc, gx, apply):
    dc = [p - q for p, q in zip(params, start, strict=True)]
    nc, nx = math.sqrt(dot(gc, gc)), math.sqrt(dot(gx, gx))
    scale = math.sqrt(dot(dc, dc))
    rho = dot(gc, gx) / (nc * nx) if nc and nx else 0.0
    u = dot(gc, dc) / nc if nc else 0.0
    v = dot(gx, dc) / nx if nx else 0.0
    a, b = correction(rho, u, v)
    if apply:
        if a:
            torch._foreach_add_(params, gc, alpha=a / nc)
        if b:
            torch._foreach_add_(params, gx, alpha=b / nx)
    actual = [p - q for p, q in zip(params, start, strict=True)]
    change = [x - y for x, y in zip(actual, dc, strict=True)]
    after = math.sqrt(dot(actual, actual))
    c_dot, x_dot = dot(gc, actual), dot(gx, actual)
    # The correction is applied to stored FP32 LoRA parameters, so verify that
    # rounding in the real displacement leaves at most a negligible residual.
    tol = 1.0e-5 * scale + 1.0e-11
    need(
        not apply or (c_dot <= tol * nc and x_dot <= tol * nx and after <= scale + tol),
        "projected displacement violates a halfspace",
    )
    return dict(
        c_norm=nc,
        x_norm=nx,
        cosine=rho if nc and nx else None,
        raw_c=u * nc,
        raw_x=v * nx,
        post_c=c_dot,
        post_x=x_dot,
        proposed_norm=scale,
        actual_norm=after,
        adjustment=math.sqrt(dot(change, change)),
        projection=apply,
        triggered=bool(apply and (a or b)),
    )
