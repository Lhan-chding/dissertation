"""Regression cases for independent versus paired-draw joint success."""
import unittest

import numpy as np

from sr_rule_speed.phase24_results import root_metrics


class JointMetricTest(unittest.TestCase):
    def test_same_marginals_different_pairing_and_cross_root_product(self):
        def draws(chart, alternate):
            return {(view, j): x for view, items in (("chart", chart), ("list", alternate))
                    for j, x in enumerate(items)}
        roots = {
            "matched": draws([1, 1, 0, 0], [1, 1, 0, 0]),
            "opposite": draws([1, 1, 0, 0], [0, 0, 1, 1]),
            "chart_only": draws([1, 1, 1, 1], [0, 0, 0, 0]),
            "list_only": draws([0, 0, 0, 0], [1, 1, 1, 1]),
        }
        result = root_metrics(roots, [("s", r) for r in roots])
        np.testing.assert_array_equal(result[:, 2:], [[.25, .5], [.25, 0], [0, 0], [0, 0]])
        self.assertEqual(result[:, 2].mean(), .125)
        self.assertEqual(result[:, 0].mean() * result[:, 1].mean(), .25)
        del roots["matched"]["list", 1]
        with self.assertRaisesRegex(ValueError, "pairing"):
            root_metrics(roots, [("s", "matched")])


if __name__ == "__main__":
    unittest.main()
