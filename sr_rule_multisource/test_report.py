"""Synthetic integration tests. Put the frozen B3 kit on PYTHONPATH."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from sr_rule_multisource.report import _counterfactual, pack, report

BRIDGE = importlib.util.find_spec("bridge")
KIT = Path(BRIDGE.origin).parent if BRIDGE and BRIDGE.origin else None


def _draw(item, arm, draw):
    row = {k: item[k] for k in ("key", "root_id", "authority", "variant", "order")}
    a = row["authority"]
    # Synthetic G8 has four successes, four binding failures, F=16.
    hit = int(draw % 2 == 0)
    source = a if hit else ("R" if a == "C" else "C")
    matches = ["R", "T"] if row["variant"] == "H" and source != "C" else [source]
    row.update(
        arm=arm,
        draw=draw,
        source="SHARED" if len(matches) > 1 else source,
        matches=matches,
        target=hit,
        S=1,
        B=hit,
        c_strict=hit,
        A=hit,
        json_valid=1,
        exact_final=hit,
        binding_sum_hit=hit,
        J_train=hit,
        J_eval=hit,
        full_text="{}",
        completion_token_count=4,
        finish_reason="balanced",
        truncated=False,
    )
    if arm in ("ONE", "BI"):
        keep = item["policy_keep"][arm]
        row.update(
            mode="counterfactual_mask",
            policy_keep=keep,
            kl_keep=1,
            F=16,
            adv_raw=2 * hit - 1,
            adv_used=keep * (2 * hit - 1),
            group_seed=item["group_seed"],
        )
        if row["variant"] == "H" and a != "C":
            row["h_replay"] = {
                k: dict(c_strict=hit, J_train=hit, J_eval=hit)
                for k in ("original", "swapped", "d3")
            }
    return row


def _inputs(out):
    for name, source, arms, draws in (
        ("dev0", "dev", ("START", "M50"), 1),
        ("pair0", "dev_pair", ("M50",), 1),
        ("g8_shadow", "train", ("ONE", "BI"), 8),
    ):
        with (out / f"{name}.jsonl").open("w") as stream:
            panel = (KIT / "data" / f"{source}.jsonl").read_text().splitlines()
            for i, item in enumerate(map(json.loads, panel)):
                if item.get("step", 1) > 1:
                    continue
                for arm in arms:
                    for d in range(draws):
                        row = _draw(item, arm, d)
                        if name == "dev0" and arm == "START" and i < 12:
                            row.update(
                                truncated=True,
                                finish_reason="length",
                                source="INVALID",
                                target=0,
                                matches=[],
                                B=0,
                                c_strict=0,
                                json_valid=0,
                                J_train=0,
                                J_eval=0,
                            )
                        print(json.dumps(row), file=stream)


@unittest.skipUnless(KIT and (KIT / "data/dev_pair.jsonl").is_file(), "requires frozen B3 kit")
class PilotReportTest(unittest.TestCase):
    def test_complete_kit_readout_and_archive(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            _inputs(out)
            diag = report(KIT, out)
            self.assertEqual(sum(diag["unique_draws"].values()), 384)
            self.assertEqual(diag["groups"]["ONE"]["active"], 9)
            self.assertEqual(diag["groups"]["BI"]["active_positive"], 9)
            self.assertEqual(diag["h_replay"]["R"]["n"], 24)
            self.assertEqual(len(diag["review_required"]), 3)
            self.assertEqual(diag["scores"]["G8/START/D3/C"]["n"], 24)
            self.assertEqual(
                json.loads((out / "dev0.json").read_text())["DEV"]["START"]["Q3"], 28 / 32
            )
            self.assertIn("优先核对", (out / "PILOT_zh.md").read_text())
            (out / "raw").mkdir()
            (out / "raw/full.jsonl").write_text("must stay on server")
            (out / "state.pt").write_text("must stay on server")
            (out / "link.json").symlink_to(out / "state.pt")
            with zipfile.ZipFile(pack(KIT, out)) as archive:
                for name in ("raw/full.jsonl", "state.pt", "link.json"):
                    self.assertNotIn(name, archive.namelist())
                for name in (
                    "dev0_pairs.json",
                    "g8_edges.json",
                    "g8_shadow.json",
                    "failure_examples.json",
                ):
                    self.assertIn(name, archive.namelist())
                for line in archive.read("SHA256SUMS").decode().splitlines():
                    digest, name = line.split("  ")
                    self.assertEqual(hashlib.sha256(archive.read(name)).hexdigest(), digest)

    def test_shadow_must_reuse_same_draw(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            _inputs(out)
            rows = list(map(json.loads, (out / "g8_shadow.jsonl").read_text().splitlines()))
            rows[0]["full_text"] = "different answer"
            with self.assertRaisesRegex(ValueError, "identical draws"):
                _counterfactual(rows)
            rows[0]["full_text"] = "{}"
            for r in rows:
                if "h_replay" in r:
                    r["h_replay"]["swapped"]["J_eval"] = 1 - r["J_eval"]
            with self.assertRaisesRegex(ValueError, "replay disagreement"):
                _counterfactual(rows)
