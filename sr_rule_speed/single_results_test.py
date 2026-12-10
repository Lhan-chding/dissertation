"""Fixed-parent contrasts must resample the same questions across both parents."""
import unittest

from sr_rule_speed import single_results


class FixedParentTest(unittest.TestCase):
    def test_opposite_effects_on_each_question_cancel_in_every_pooled_draw(self):
        data = []
        for task, arms in single_results.ARMS.items():
            for parent in single_results.PARENTS:
                for arm in ("START", *arms):
                    for panel, size in (("AUTH_MAIN", 256), ("RETENTION", 128)):
                        for i in range(size):
                            sign = 1 if i % 3 else -1
                            shift = (.25 if parent == "b0" else -.25) * sign
                            score = .5 + (shift if arm == "M50" else 0)
                            data.append(dict(task=task, parent=parent, arm=arm, panel=panel, root_id=i,
                                             step=0 if arm == "START" else 24, stratum=i % 4,
                                             chart=score, Q_ind=score, Q_pair=score, retention_SBA=score))
        rows = single_results.fixed_contrasts(data)
        self.assertEqual(15, sum(row["registered"] for row in rows))
        primary = {r["parent"]: r for r in rows if r["primary"]}
        self.assertGreater(primary["b0"]["ci95_low"], 0)
        self.assertLess(primary["b1"]["ci95_high"], 0)
        for field in ("difference", "ci95_low", "ci95_high", "ci99_low", "ci99_high"):
            self.assertEqual(primary["equal_parents"][field], 0.0)


if __name__ == "__main__":
    unittest.main()
