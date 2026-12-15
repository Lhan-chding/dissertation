"""Bind the continuation controller to a pre-existing design before the first GPU job."""

from pathlib import Path

from .common import RUN, read, require, save, sha
from .registry import Q, graph


def activate():
    freeze = read(RUN / "DESIGN_FREEZE.json")
    code = Path(__file__).parent
    require(not list((Q / "workers").glob("*.json")), "GPU worker already active")
    require(not list((Q / "done").glob("replay*.json")), "Replay already completed")
    for name, digest in freeze["code"].items():
        if name != "dispatch":
            require(sha(code / (name + ".py")) == digest, "Frozen science module differs: " + name)
    import json

    require(json.loads(json.dumps(graph())) == read(Q / "plan.json"), "Dependency graph differs")
    save(
        RUN / "CONTINUATION.json",
        dict(
            prior=freeze["code"]["dispatch"],
            design=sha(RUN / "DESIGN_FREEZE.json"),
            current={
                name: sha(code / (name + ".py"))
                for name in (
                    "dispatch",
                    "progress",
                    "continuation",
                    "delivery",
                    "process",
                    "behavior",
                    "mechanism_summary",
                    "plots",
                )
            },
            change="Server-side requeue, slot replenishment, progress and milestone reports before GPU allocation",
            unchanged="Scientific inputs, 1930 queue items, training, evaluation, E0/E1 and cache identity",
        ),
        immutable=True,
    )


if __name__ == "__main__":
    activate()
