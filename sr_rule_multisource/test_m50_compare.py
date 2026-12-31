from unittest import TestCase

from . import m50_compare
from .test_m50_report import batches


class CompareTests(TestCase):
    def test_normalize_native_flags_and_verify_masks(self):
        scores = [
            dict(
                s, truncated=False, request_id=str(i), adv_raw=0.5, adv_used=0.5 * s["policy_keep"]
            )
            for i, s in enumerate(batches()[:128])
        ]
        rows = [dict(s, policy_keep={"ONE": s["policy_keep"]}) for s in scores[::8]]
        traces = [dict(row_id=s["request_id"], advantage=s["adv_used"]) for s in scores]
        result = m50_compare.checked_step("ONE", 1, rows, scores, traces)
        self.assertTrue(all(type(s["truncated"]) is int for s in result))
        self.assertIs(scores[0]["truncated"], False)
        for bad in (dict(draw=1), dict(adv_used=0.25), dict(group_seed="changed")):
            with self.assertRaisesRegex(ValueError, "Incorrect training trace"):
                m50_compare.checked_step(
                    "ONE", 1, rows, [dict(scores[0], **bad), *scores[1:]], traces
                )

    def test_training_summary_from_native_flags(self):
        data = [dict(s, truncated=bool(i % 2)) for i, s in enumerate(batches())]
        normalized = [m50_compare.m50_observe.observation(s) for s in data]
        result = m50_compare.m50_report.train_summary(normalized)
        for arm in ("ONE", "BI"):
            self.assertEqual(result[arm]["all"]["all"]["total"]["truncated"], 256)
