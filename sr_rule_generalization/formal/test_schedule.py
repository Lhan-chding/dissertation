from copy import deepcopy

import pytest

from sr_rule_generalization.formal.schedule import ARMS, schedule


def sample_schedule():
    targets, masks, panel = [], [], []
    for step in range(1, 25):
        for slot, cell in enumerate(["CD", "XD"] * 6 + ["CE", "XE"] * 2):
            fields = dict(step=step, slot=slot, authority=cell[0], variant=cell[1])
            key = f"B.M50.{step:02}.{slot:02}"
            targets.append(
                dict(fields, key=key, block="TRAIN", task="B", draw_seeds=list(range(8)))
            )
            for arm in ARMS:
                masks.append(
                    dict(
                        fields,
                        arm=arm,
                        input_key=key,
                        key=f"B.{arm}.{step:02}.{slot:02}",
                        policy_keep=int(arm == "M50" or cell[0] == "X"),
                        kl_keep=1,
                        denominator=128,
                    )
                )
    for n in range(256):
        item = dict(key=f"B.MAIN2.{n:04}", stratum=n // 64, root_id=n // 2, authority="CX"[n % 2])
        seeds = [str(n * 4 + j) for j in range(4)]
        targets.append(dict(item, block="MAIN2", task="B", seeds=seeds))
        panel.extend(dict(item, draw=i, draw_seed=seeds[i]) for i in range(2))
    return targets, masks, panel


def test_separate_eval_streams():
    inputs = sample_schedule()
    original = deepcopy(inputs)
    _, arms, draws = schedule(*inputs)
    assert inputs == original
    assert len({r["key"] for r in draws}) == 512
    assert [r["seeds"] for r in draws[:4]] == [["0"], ["1"], ["4"], ["5"]]
    assert all(sum(m["policy_keep"] for m in b) == 8 for b in arms["MZERO_C"])


@pytest.mark.parametrize("field,value", [("kl_keep", 0), ("denominator", 64), ("policy_keep", 1)])
def test_reject_mask_drift(field, value):
    targets, masks, panel = sample_schedule()
    masks[1][field] = value
    with pytest.raises(ValueError, match="alignment"):
        schedule(targets, masks, panel)


def test_do_not_accept_duplicate_draw():
    targets, masks, panel = sample_schedule()
    panel[1] = panel[0]
    with pytest.raises(ValueError, match="alignment"):
        schedule(targets, masks, panel)
