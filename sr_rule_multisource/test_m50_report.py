"""Synthetic panels for the held-out M50 warm-start comparison."""

import json
import unittest

from . import m50_report as report
from .m50_panel import plan


def sample(arm, root, order, role, source):
    hit = int(source == role)
    key = f"private-root-{root}-{order}-{role}"
    return dict(
        arm=arm,
        root_id=f"private-root-{root}",
        authority=role,
        order=order,
        source=source,
        variant="D3",
        draw=0,
        key=key,
        prompt_tensor_hash=key,
        seed=f"{root}{'CRT'.index(role)}",
        target=hit,
        S=1,
        B=hit,
        A=hit,
        json_valid=1,
        truncated=0,
        J_train=hit,
        J_eval=hit,
        full_text="private-answer",
    )


def panel():
    rows = []
    for arm in report.ARMS:
        for root in range(32):
            for order in ("RT", "TR"):
                for role in "CRT":
                    source = role
                    if arm == "M50" and role == "T":
                        source = order[-1] if root < 30 else order[0]
                    if arm == "ONE" and root < 6 and order == "TR" and role == "T":
                        source = "R"
                    row = sample(arm, root, order, role, source)
                    if arm == "BI" and root == 0 and order == "RT" and role == "C":
                        row.update(J_eval=0, J_train=0, A=0)
                    rows.append(row)
    return rows


def batches():
    rows = []
    for arm in ("ONE", "BI"):
        for step in range(4):
            slot = 0
            for j in range(6):
                _, order, masks = plan(step, j)
                for role, mask in masks.items():
                    for draw in range(8):
                        src = "R" if role == "T" and draw < 3 else role
                        sample_row = sample(arm, j + 6 * step, order, role, src)
                        rows.append(
                            dict(
                                sample_row,
                                step=step + 1,
                                slot=slot,
                                draw=draw,
                                policy_keep=mask[arm],
                                kl_keep=1,
                                mode="on_policy",
                                group_seed=sample_row["seed"],
                                F=15 if role == "T" else 0,
                            )
                        )
                    slot += 1
    return rows


class PairedEvaluation(unittest.TestCase):
    def test_orders_and_primary(self):
        result = report.summarize(panel()[::-1])
        self.assertEqual(result["counts"]["M50"]["both"]["CR"], 32)
        self.assertEqual(result["counts"]["M50"]["both"]["Q3"], 0)
        self.assertEqual(result["counts"]["M50"]["RT"]["joint"]["Q3"], 30)
        self.assertEqual(result["counts"]["M50"]["TR"]["joint"]["Q3"], 2)
        self.assertEqual(result["orders"]["M50"]["T"]["first"], 2)
        self.assertEqual(result["orders"]["M50"]["T"]["last"], 30)
        self.assertEqual(result["counts"]["BI"]["both"]["Q3"], 32)
        self.assertEqual(result["counts"]["BI"]["both"]["J_eval"], 31)
        self.assertEqual(result["counts"]["BI"]["RT"]["C"]["lost_reward"], {"answer": 1})
        self.assertEqual(
            result["primary"],
            dict(
                gain=6,
                loss=0,
                both=26,
                neither=0,
                delta_pp=18.75,
                BI=32,
                ONE=26,
                p_exact_descriptive=0.03125,
            ),
        )
        self.assertEqual(report._exact(0, 0), 1.0)
        self.assertEqual(report._exact(1, 7), 18 / 256)
        self.assertNotIn("private-", json.dumps(result, allow_nan=False))

    def test_invalid_binding_kept(self):
        rows = panel()
        rows[0].update(source="INVALID", json_valid=0, truncated=1, target=0, J_train=0, J_eval=0)
        counts = report.summarize(rows)["counts"]["M50"]["RT"]["C"]
        self.assertEqual((counts["sources"]["INVALID"], counts["n"], counts["target"]), (1, 32, 31))

    def test_reject_bad_panel_or_pairing(self):
        rows = panel()
        for bad in (
            rows[:-1],
            [*rows[:-1], rows[0]],
            *(
                [dict(rows[0], **change), *rows[1:]]
                for change in (
                    dict(seed="wrong"),
                    dict(prompt_tensor_hash="changed"),
                    dict(source="SHARED"),
                    dict(variant="H"),
                    dict(target=0),
                )
            ),
        ):
            with self.assertRaises(ValueError):
                report.summarize(bad)


class TrainedGroups(unittest.TestCase):
    def test_actual_contrasts_and_masks(self):
        results = report.train_summary(batches()[::-1])
        one, bi = (results[a]["all"] for a in ("ONE", "BI"))
        self.assertEqual(one["all"]["total"]["policy_groups"], 36)
        self.assertEqual(one["all"]["edges"]["T->R"]["open_separable"], 0)
        self.assertEqual(one["all"]["edges"]["R->T"]["active_positive"], 0)
        self.assertEqual(bi["all"]["edges"]["T->R"]["active_positive"], 12)
        for order in ("RT", "TR"):
            self.assertEqual(bi[order]["edges"]["T->R"]["active_both"], 6)
            self.assertEqual(bi[order]["edges"]["T->C"]["active_both"], 0)
            self.assertEqual(bi[order]["edges"]["T->C"]["active_separable"], 6)
        self.assertNotIn("private-", json.dumps(results, allow_nan=False))

    def test_reject_invalid_group(self):
        rows = batches()
        for bad in (
            rows[1:],
            [*rows[1:], rows[-1]],
            *(
                [dict(rows[0], **change), *rows[1:]]
                for change in (dict(policy_keep=0), dict(F=1), dict(kl_keep=0), dict(key="bad"))
            ),
        ):
            with self.assertRaises(ValueError):
                report.train_summary(bad)

    def test_detect_budget_change(self):
        rows = batches()
        for row in rows[:8]:
            row["policy_keep"] = 0
        with self.assertRaisesRegex(ValueError, "budget"):
            report.train_summary(rows)
