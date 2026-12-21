"""Operational scope for the December 21 queue change. The frozen plan stays intact."""

from .common import read, require


def generalization(unit):
    return unit["op"] == "eval" and unit["row"]["panel"] in ("ALIAS", "MAP_ONLY")


def optional(unit):
    if not generalization(unit):
        return False
    row = unit["row"]
    return row["task"] != "A" or row["arm"] not in ("START", "M50", "MZERO_L")


def priority_group(unit):
    """Single-card H2, E1 measurements, E1 generations, other work, generalization."""
    if unit["op"] == "e1":
        return 1
    if unit["op"] == "eval":
        row = unit["row"]
        if (
            row["panel"] == "MAIN2"
            and row["task"] == "A"
            and row["arm"] in ("J_BI", "J_C", "J_X")
            and int(row["step"]) == 24
        ):
            return 0
        if row["panel"] == "E1_FREE":
            return 2
        if generalization(unit):
            return 4
    return 3


def scoped_jobs(jobs, run):
    path = run / "SCHEDULING.json"
    if not path.exists():
        return jobs
    policy = read(path)
    omitted = set(policy["deferred"])
    require(policy["policy"] == "H2_E1" and omitted, "Unknown scheduling policy")
    require(all(k in jobs and optional(jobs[k]) for k in omitted), "Invalid deferred task")
    require(not any(omitted.intersection(j["deps"]) for j in jobs.values()), "Required task")
    return {k: j for k, j in jobs.items() if k not in omitted}
