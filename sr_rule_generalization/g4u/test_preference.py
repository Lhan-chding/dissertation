"""Verify the isolated likelihood contrast without model calls."""

import pytest

from sr_rule_generalization.g4u.preference import candidate, compare, evidence


class Characters:
    @staticmethod
    def encode(text, add_special_tokens):
        assert not add_special_tokens
        return list(map(ord, text))

    @staticmethod
    def decode(ids, clean_up_tokenization_spaces):
        assert not clean_up_tokenization_spaces
        return "".join(map(chr, ids))


@pytest.mark.parametrize("authority,tag", [("C", "Beta"), ("X", "ReportBeta")])
def test_preference(authority, tag):
    case = dict(
        world=dict(categories=["Lamp", "Cup"], series={"Beta": [54, 18]}),
        report_beta={"Lamp": 58, "Cup": 13},
        query={"selected_categories": ["Lamp", "Cup"]},
    )
    row = dict(authority=authority, private_case={"task": case})
    texts = [evidence(row, s) for s in ["C", "X"]]
    assert all(
        f'"series": "{tag}"' in t and "answer" not in t and "aggregate" not in t for t in texts
    )
    pair = [candidate(Characters, t) for t in texts]
    assert len(pair[0][1]) == 4
    result = compare(lambda ids: [-float(chr(i) == "4") for i in ids], pair)
    assert result["first"] == result["digits"] == result["sequence"] == -1.0
    with pytest.raises(ValueError, match="unmatched"):
        compare(None, [pair[0], pair[0]])


def test_prefill_is_shared():
    pair = [([1, 2], [1]), ([1, 3], [1])]
    with pytest.raises(ValueError, match="causal prefix"):
        compare(lambda ids: [-ids[1], 0], pair)
    with pytest.raises(ValueError, match="bad scores"):
        compare(lambda ids: [0, float("nan")], pair)


def test_instruction_gap_is_not_chart_bias():
    from sr_rule_generalization.g4u.preference_summary import summarize

    def outcome(margin):
        return dict(first=margin, digits=margin, sequence=margin, chart=[-2], report=[-2 - margin])

    rows = [
        dict(
            key=f"B.DEV.{i:04}",
            side="CX"[i % 2],
            operation="mean" if i < 32 else "sum",
            pre=outcome(1 - i % 2),
            post=outcome(2 - i % 2),
        )
        for i in range(64)
    ]
    receipt = dict(rows=rows, updates=0, draws=0, parent=dict(policy="g1"), pre="g0", post="g1")
    agg = summarize(receipt)["all_digits"]
    assert agg["chart_bias"]["increases"] == 32
    assert agg["instruction_gap"]["mean_change"] == 0
    rows[0]["key"] = "B.DEV.0002"
    with pytest.raises(ValueError, match="pairing"):
        summarize(receipt)
