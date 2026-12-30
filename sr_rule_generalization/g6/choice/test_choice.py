from copy import deepcopy

import pytest

from sr_rule_generalization.g5.source import route
from sr_rule_generalization.g6.choice.decision_stats import gate, summarize
from sr_rule_generalization.g6.choice.prompts import execute, selector
from sr_rule_generalization.g6.choice.readout import check_panel, paired
from sr_rule_generalization.v4.series_fix import chart
from sr_rule_generalization.v4.test_cues import query


def test_executor_uses_only_selected_instruction():
    c, x = [chart(query(mode)) for mode in ("chart", "report")]
    assert selector(c).removesuffix("CHART") == selector(x).removesuffix("REPORT")
    assert execute(c, "C") == execute(x, "C") == c
    assert execute(c, "X") == execute(x, "X") == route(x)
    with pytest.raises(ValueError):
        selector(chart(query("chart", only=True)))
    with pytest.raises(ValueError):
        execute(c + "\nextra", "X")


def fixture():
    data = []
    for i, cell in enumerate(["CD", "XD"] * 32 + ["CD", "XD"] * 6 + ["CE", "XE"] * 2):
        n = 1 if i < 64 else 8

        def samples(s, cell=cell, n=n):
            c = int(s == cell[0])
            return [
                dict(J=c, c=c, source=s, route=s, route_correct=c, valid=1, truncated=0)
                for _ in range(n)
            ]

        options = {s: samples(s) for s in "CX"}
        actions = ["C"] * 4 + ["X"] * 4 if n == 8 else ["C"]
        data.append(
            dict(
                key=i,
                root=i // 2,
                cell=cell,
                block="DEV" if n == 1 else "TRAIN",
                operation="sum" if i % 4 < 2 else "mean",
                p=0.5,
                raw_p=0.5,
                logit=0,
                options=options,
                actions=actions,
                chosen=[options[s][j] for j, s in enumerate(actions)],
            )
        )
    return data


@pytest.mark.parametrize("source", ["OTHER", "INVALID", "X"])
def test_gate_needs_real_opposite_operands_on_each_side(source):
    data = fixture()
    assert gate(data)["passed"]
    for r in data[64:]:
        if r["cell"] == "XD":
            for x in r["chosen"][:4]:
                x.update(source=source, c=int(source == "X"))
    audit = gate(data)
    assert audit["checks"]["mixed"] and not audit["checks"]["XD"] and not audit["passed"]


def test_gate_rejects_constant_or_reversed_rewards():
    data = fixture()
    for r in data[64:]:
        for item in r["chosen"]:
            item["J"] = 1 - item["J"]
    assert not gate(data)["passed"]
    for r in data[64:]:
        for item in r["chosen"]:
            item["J"] = 1
    assert not gate(data)["checks"]["mixed"]
    with pytest.raises(ValueError):
        gate(data[:-1])


def test_expected_is_distinct_from_draws_and_stratified_by_operation():
    data = fixture()
    summary = summarize(data)
    assert summary["c_expected"]["both"] == 0.25 and summary["c_observed"]["both"] == 0
    post = deepcopy(data)
    for d in post:
        if d["cell"] == "XD" and d["operation"] == "sum":
            d["p"] = 0.25
    contrast = paired(post, data)
    assert contrast["sum"]["delta_pp"] == 12.5 and contrast["mean"]["positive"] == 0
    assert contrast["all"]["delta_pp"] == 6.25 and not any(contrast["dev_changes"].values())


def test_route_audit_rejects_reward_based_selection():
    data = fixture()
    uniforms = {
        r["key"]: [0.1] if r["block"] == "DEV" else [(i + 0.5) / 8 for i in range(8)] for r in data
    }
    check_panel(data, data, uniforms)
    altered = deepcopy(data)
    altered[1]["chosen"] = altered[1]["options"]["X"]
    with pytest.raises(ValueError, match="selection"):
        check_panel(data, altered, uniforms)


def test_uniform_chart_shift_is_not_instruction_following():
    pre = fixture()
    post = deepcopy(pre)
    for d in post:
        d["p"] += 0.125
    comparison = paired(post, pre)["exploratory"]
    assert comparison["delta_gap_pp"] == 0
    assert comparison["gap_increased"] == comparison["correctly_ordered_after"] == 0
