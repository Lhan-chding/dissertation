import json

import pytest

from sr_rule_generalization.g5.source import route
from sr_rule_generalization.v4.series_fix import chart
from sr_rule_generalization.v4.test_cues import query


@pytest.mark.parametrize("side,only", [("chart", True), ("chart", False), ("report", False)])
def test_public_repair_preserves_problem(side, only):
    old = chart(query(side, only=only))
    src = old.splitlines()
    dst = route(old).splitlines()
    assert len(dst) == len(src)
    assert dst[:4] == [src[-6], src[-4], src[-3], src[-2]]
    assert dst[-1] == src[-1]
    if only:
        assert "REPORT" not in route(old)
    else:
        assert dst[-2] == src[0]
        assert route(old).count(src[0]) == 1
    assert not any(c.isdigit() for c in dst[4])
    assert json.loads(dst[3])["answer"] == "RESULT"


def test_reject_mismatch():
    old = chart(query("report"))
    for bad in (old.replace("ReportBeta", "Beta"), old.split("\n", 1)[1], old + "\nmore"):
        with pytest.raises(ValueError):
            route(bad)


def test_behaviour_success_needs_both_sides():
    from sr_rule_generalization.g5.compare import metrics

    def row(i):
        def values(hit):
            return dict(
                c=hit,
                J=hit,
                J_eval=hit,
                source=("CX"[i % 2] if hit else "OTHER"),
                known=1,
                valid=1,
                truncated=0,
                calc="correct",
            )

        return dict(
            key=f"B.DEV.{i:04}",
            block="DEV",
            image=str(i // 2),
            operation="sum",
            cell="CX"[i % 2] + "D",
            same_text=0,
            same_operands=0,
            switch=0,
            **{"pre_" + k: v for k, v in values(int(i == 0)).items()},
            **{"post_" + k: v for k, v in values(int(i in (2, 3))).items()},
        )

    draws = [row(i) for i in range(64)]
    assert metrics(draws)["improved_without_side_loss"]
    draws[4].update(pre_c=1, pre_source="C")
    assert not metrics(draws)["improved_without_side_loss"]


def test_patch_depends_on_source_only():
    from sr_rule_generalization.g5.report_only import repair

    for only in (True, False):
        prompt = chart(query("chart", only=only))
        assert repair(prompt) == prompt
    report = chart(query("report"))
    assert repair(report) == route(report)
    with pytest.raises(ValueError):
        repair(report.replace("field: REPORT", "field: CHART"))
