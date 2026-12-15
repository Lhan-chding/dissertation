"""CPU regression checks for branch masks, exact replay and old-path identity."""

from __future__ import annotations

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from . import common, train


class TrainingTests(unittest.TestCase):
    def test_g8_mask_no_renormalization(self):
        nominal = [-1.0, 1.0] * 4
        actual = train._apply_mask(nominal, "1")
        self.assertEqual(actual, nominal)
        self.assertIsNot(actual, nominal)
        for mask in (0, "0"):
            self.assertEqual(train._apply_mask(nominal, mask), [0.0] * 8)
        for bad in ("false", "00", None, "0.0", True, -1, 2, 1.5):
            with self.assertRaises(ValueError):
                train._apply_mask(nominal, bad)
        for bad in (nominal[:-1], [float("nan")] * 8):
            with self.assertRaises(ValueError):
                train._apply_mask(bad, 0)

    def test_no_kl_gradient_on_noxkl(self):
        x = torch.tensor(0.75, requires_grad=True)
        policy, kl = x * 0.0, 0.02 * x.square()
        terms = dict(loss=policy + kl, native=policy, aux=policy, kl=kl, kl_unweighted=x.square())
        self.assertIs(train.masked_terms(terms, "1"), terms)
        disabled = train.masked_terms(terms, "0")
        self.assertEqual(float(disabled["kl"]), 0)
        self.assertEqual(disabled["kl_unweighted"], terms["kl_unweighted"])
        self.assertEqual(torch.autograd.grad(disabled["loss"] / 128, x, retain_graph=True)[0], 0)
        enabled = torch.autograd.grad(terms["loss"] / 128, x)[0]
        self.assertAlmostEqual(float(enabled), 0.03 / 128, places=10)

    def test_deployed_loss_when_available(self):
        dep = Path("reference/cluster_sources/locked_dependencies/native_files/sr_f6/objective.py")
        archive = common.ROOT / "artifacts/sr_satdose_20261112/delivery_20261207/reproduction"
        paths = (common.BUNDLE / dep, archive / dep.relative_to("reference"))
        src = next((p for p in paths if p.is_file()), None)
        if src is None:
            self.skipTest("Production objective will be tested by each cluster replay")
        spec = importlib.util.spec_from_file_location("loss_for_test", src)
        obj = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(obj)
        audit = train.calibrate_masks(obj.sequence_loss)
        self.assertEqual(audit["denominator"], 128)
        self.assertTrue(audit["retained_kl_active"])

    def test_join_by_request_instead_of_row_position(self):
        groups = [
            dict(group_id=i, slot=i, request_ids=list(range(8 * i, 8 * i + 8))) for i in range(16)
        ]
        raw = [dict(request_id=i) for i in range(128)]
        summaries = [dict(group_id=i) for i in range(16)]
        args = [groups[::-1], raw[42:] + raw[:42], raw[::-1], summaries[::-1]]
        self.assertEqual(train._ordered(*args), (groups, raw, raw, summaries))
        args[1][0] = args[1][1]
        with self.assertRaises(ValueError):
            train._ordered(*args)

    def test_replay_checks_more_than_policy(self):
        expected = dict.fromkeys(train.DIGESTS, "original")
        expected["step"] = 9
        train._verify(dict(expected), expected)
        for field in (*train.DIGESTS, "step"):
            with self.assertRaises(ValueError):
                train._verify({**expected, field: "wrong"}, expected)

    def test_window_fork_cannot_cross_parent_or_use_incomplete_batch(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(common, "OLD", Path(tmp)):
            spec = dict(
                task="B",
                arm="MID",
                from_arm="MZERO_L",
                from_step="8",
                parent="b1",
                optimizer="restore_full",
            )
            folder = train._dir(train._old_path("B", "b1", "MZERO_L"), 8)
            folder.mkdir(parents=True)
            marker = dict(
                step=8,
                identity=dict(
                    task="B_VALUES", arm="MZERO_L", parent="b0", train_seed=train.SEED, replicate=1
                ),
            )
            common.save(folder / "COMMIT.json", marker)
            with self.assertRaises(ValueError):
                train._origin(spec, "freeze")
            marker["identity"]["parent"] = "b1"
            common.save(folder / "COMMIT.json", marker)
            self.assertEqual(train._origin(spec, "freeze"), folder)
            with (
                patch.object(train, "_reuse_arm", return_value={}) as cache,
                self.assertRaises(ValueError),
            ):
                train._reuse([dict(step=9, slot=i) for i in range(16)], {}, spec)
            self.assertEqual(cache.call_args.args[-1], "MZERO_L")

    def test_reuse_remaps_image_root_and_rejects_rng_or_prompt_changes(self):
        # The historical public image path is absolute. Repointing only image_file
        # would violate the production input loader's root containment check.
        with tempfile.TemporaryDirectory() as tmp, patch.object(common, "OLD", Path(tmp)):
            old = train._old_path("A", "b0", "M50")
            folder = train._dir(old, 1)
            folder.mkdir(parents=True)
            endpoint = dict(policy_sha256="p", reference_sha256="r")
            spec = dict(task="A", parent="b0", arm="F33")
            cases, rows = [], []
            for i in range(16):
                ids = [f"old-{i}-{j}" for j in range(8)]
                g = dict(
                    task="A_TIES",
                    parent="b0",
                    train_seed=train.SEED,
                    arm="M50",
                    step=1,
                    slot=i,
                    request_ids=ids,
                    group_id=f"old-{i}",
                    root_id=i,
                    group_seed=200 + i,
                    draw_seeds=list(range(8)),
                    authority="chart",
                    input_id="key",
                    case_id="old_case",
                    image_sha256="hash",
                    prompt="test",
                    assistant_prefill="{",
                    image_file="/old/images/a.png",
                )
                cases.append(g)
                for j, rid in enumerate(ids):
                    rows.append(
                        dict(
                            g,
                            request_id=rid,
                            draw_seed=j,
                            draw=j,
                            model_input={k: g[k] for k in ("prompt", "image_sha256", "image_file")},
                            group_row_index=j,
                            group_size=8,
                            run_root="/old/images",
                            root="/old/images",
                            generation_status="COMPLETE",
                            technical_validation_errors=[],
                            finish_reason="balanced",
                            tokens=[1],
                            raw_tokens=[1],
                            completion_token_count=1,
                            sampler_logprobs=[-1.0],
                            sampler_logprob_source="actual_generate_raw_logits_selected_token",
                            generated_text="}",
                            full_text="{}",
                            **endpoint,
                        )
                    )
            files = {}
            for filename, values in (("CASES.jsonl", cases), ("RAW.jsonl", rows[::-1])):
                train.tx.write_rows(folder / filename, values)
                files[filename] = train.tx.sha(folder / filename)
            identity = dict(train_seed=train.SEED)
            genesis = train._dir(old, 0) / "COMMIT.json"
            common.save(genesis, dict(step=0, identity=identity, **endpoint))
            common.save(
                folder / "COMMIT.json",
                dict(
                    step=1,
                    identity=identity,
                    artifact_sha256=files,
                    previous_commit_sha256=train.tx.sha(genesis),
                ),
            )
            group = dict(
                cases[0],
                image_file="/new/images/a.png",
                group_id="new",
                case_id="new_case",
                arm="F33",
                request_ids=[f"new-{i}" for i in range(8)],
            )
            hit = train._reuse([group], endpoint, spec)
            for i, row in enumerate(hit[0]):
                train._validate_draw(group, i, row)
                self.assertEqual(row["run_root"], "/new/images")
                self.assertEqual(row["root"], "/new/images")
                self.assertEqual(row["reuse"]["request_id"], f"old-0-{i}")
            for change in (
                dict(group_seed=123),
                dict(prompt="changed"),
                dict(image_sha256="changed"),
            ):
                self.assertFalse(train._reuse([dict(group, **change)], endpoint, spec))
            with self.assertRaises(ValueError):
                train._reuse([group], dict(endpoint, policy_sha256="changed"), spec)

    def test_replay_rejects_traversal_and_invalid_cells(self):
        for task, parent, arm in (
            ("A", "../b0", "M50"),
            ("B", "b1", "ALIGN"),
            ("A", "b0", "../M50"),
        ):
            with self.assertRaises(ValueError):
                train._old_path(task, parent, arm)
        with self.assertRaises(ValueError):
            train.restore("B", "b1", "M50", 25)


if __name__ == "__main__":
    unittest.main()
