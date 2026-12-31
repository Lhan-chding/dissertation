"""Public view assignment. No model outputs or answer metadata."""


def near(prompt):
    lines = prompt.splitlines()
    if (
        len(lines) != 7
        or not lines[0].startswith("REPORT BETA: ")
        or lines[-1]
        not in ("Active source for every field: CHART", "Active source for every field: REPORT")
        or "\n".join(lines) != prompt
    ):
        raise ValueError("unknown G4F public layout")
    return "\n".join([*lines[1:-1], lines[0], lines[-1]])


def mixed_ids(ids, alternate):
    if (
        ids.ndim != 2
        or ids.shape[0] != 8
        or alternate.shape != ids[:1].shape
        or not ids.equal(ids[:1].expand_as(ids))
        or ids[:1].equal(alternate)
    ):
        raise ValueError("bad public prompt batch")
    out = ids.clone()
    out[1::2] = alternate
    return out
