"""Build an isolated MZERO_L from the byte-locked G4U implementation."""

import hashlib
from pathlib import Path


def pinned(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(path)
    return path.read_text()


def swap(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f"anchor {old!r} changed")
    return text.replace(old, new)


def materialize(step_path, driver_path, target):
    step = pinned(step_path, "dce5847347f33db15078f7e6aa9adf631f81f333421d19732262da30c8614063")
    driver = pinned(driver_path, "751036524fcbeceda3d9c7662eb17957596c7cb37f789d0f488929028eedf660")
    # Keep the original batch keys and independent mask audit exactly as before.
    step = swap(step, "Single Gemma M50 transaction", "Single Gemma MZERO_L transaction")
    step = swap(step, 'arm="M50"', 'arm="MZERO_L"', 3)
    step = swap(step, 'commit["arm"] == "M50"', 'commit["arm"] == "MZERO_L"')
    step = swap(step, 'masks["M50", i]["A_used"]', 'masks["MZERO_L", i]["A_used"]')
    step = swap(step, 'if arm == "M50":', 'if arm == "MZERO_L":')
    step = swap(
        step,
        "for arm in ARMS:\n                mask =",
        'for arm in ("MZERO_L", "M50", "F33"):\n                mask =',
    )
    step = swap(
        step,
        '        and update["task"] == task',
        '        and update["arm"] == "MZERO_L"\n        and update["task"] == task',
    )
    driver = swap(
        driver,
        "from sr_rule_gemma_pilot import backend, oracle, preflight, step",
        "from sr_rule_gemma_pilot import backend, oracle, preflight\n"
        "import control_step as step\nfrom guard import check_masks, score_preferences\n"
        "backend.step = step",
    )
    driver = swap(driver, "sr_rule_gemma_step_20261230", "sr_rule_gemma_native_control_20261230")
    driver = swap(driver, 'arm="M50"', 'arm="MZERO_L"')
    driver = swap(
        driver, "post_draws=200,", 'post_draws=64,\n        step_sha=sha(W/"control_step.py"),'
    )
    driver = swap(
        driver, "        ledger(e, d)", "        ledger(e, d)\n        score_preferences(e, d)"
    )
    driver = swap(
        driver,
        "    for key, j in d.jobs.items():",
        "    for key, j in list(d.jobs.items())[:64]:\n"
        '        need(key.startswith("B.DEV."), "DEV only")',
        2,
    )
    driver = swap(driver, "need(len(rows) == 200", "need(len(rows) == 64")
    driver = swap(driver, "for key in SMOKE:", "for key in SMOKE[:1]:")
    driver = swap(
        driver,
        "    done = dict(\n        answers=i,",
        "    check_masks(W, committed=True)\n    done = dict(\n"
        '        arm="MZERO_L", preferences=sha(W/"preference.json"), answers=i,',
    )
    driver = swap(
        driver,
        '        store(W / "plan.json", data.plan)',
        '        check_masks(W, committed=False)\n        store(W / "plan.json", data.plan)',
    )
    for name, body in (("control_step.py", step), ("control_driver.py", driver)):
        path = target / name
        compile(body, str(path), "exec")
        if not path.exists():
            with path.open("x") as f:
                f.write(body)
        if path.read_text() != body:
            raise ValueError("frozen control implementation drift")


if __name__ == "__main__":
    src = Path.cwd().parent
    materialize(
        src / "sr_rule_generalization_20261229/G/sr_rule_gemma_pilot/step.py",
        src / "sr_rule_gemma_step_20261230/sr_rule_generalization/g4u/driver.py",
        Path.cwd(),
    )
