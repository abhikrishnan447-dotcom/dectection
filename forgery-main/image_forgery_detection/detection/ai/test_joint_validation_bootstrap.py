"""Tests for group-bootstrap threshold diagnostics."""

import unittest

from .analyze_joint_validation import bootstrap_validation_threshold


class JointValidationBootstrapTests(unittest.TestCase):
    def test_bootstrap_resamples_source_groups_deterministically(self):
        rows = [
            {"dataset": "casia", "source_group": "a", "true_label": "genuine", "forged_score": "0.1"},
            {"dataset": "casia", "source_group": "a", "true_label": "forged", "forged_score": "0.8"},
            {"dataset": "comofod", "source_group": "b", "true_label": "genuine", "forged_score": "0.4"},
            {"dataset": "comofod", "source_group": "b", "true_label": "forged", "forged_score": "0.9"},
        ]

        first = bootstrap_validation_threshold(rows, target_recall=0.75, iterations=25, seed=7)
        second = bootstrap_validation_threshold(rows, target_recall=0.75, iterations=25, seed=7)

        self.assertEqual(first, second)
        self.assertEqual(first["independent_source_groups"], 2)
        self.assertFalse(first["uses_test_data"])
        self.assertEqual(first["point_estimate"]["recall_forged"], 1.0)


if __name__ == "__main__":
    unittest.main()
