from pathlib import Path

import pytest

from sr_rule_generalization.g6.native.build import materialize, swap


def test_reproducible_masked_step(tmp_path):
    root = Path(__file__).resolve().parents[3]
    paths = (
        root / "sr_rule_gemma_pilot/step.py",
        root / "sr_rule_generalization/g4u/driver.py",
        tmp_path,
    )
    materialize(*paths)
    materialize(*paths)
    target = tmp_path / "control_step.py"
    content = target.read_text()
    assert content.count("opt.step()") == 1
    assert 'if arm == "MZERO_L":' in content
    assert '(terms["loss"] / 128).backward()' in content
    assert 'if arm == "M50":' not in content
    assert 'masks["M50", slot]["root_id"]' in content
    target.write_text("changed")
    with pytest.raises(ValueError, match="drift"):
        materialize(*paths)


def test_reject_drift():
    with pytest.raises(ValueError):
        swap("aa", "a", "b")
