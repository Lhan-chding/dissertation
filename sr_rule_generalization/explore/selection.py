"""Frozen order for the two format-recovery branches."""

SCALES = {"V": 0.05, "V40": 0.4, "V65": 0.65}


def choose(gates):
    if gates["V"]:
        raise ValueError("initial proposal did not fail")
    for name in ("V40", "V65"):
        if gates[name]:
            return name
    raise ValueError("no proposal passed")
