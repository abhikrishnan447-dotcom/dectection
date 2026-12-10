"""Small deterministic tests for validation-only experiment utilities."""

import unittest

import numpy as np

from .analyze_casia1_validation import (
    _bootstrap_by_group,
    _choose_threshold,
    _confusion_metrics,
)


class ValidationThresholdTests(unittest.TestCase):
    def test_confusion_metrics_follow_genuine_then_forged_order(self):
        scores = np.asarray([0.1, 0.7, 0.3, 0.8])
        labels = np.asarray([0, 0, 1, 1])

        metrics = _confusion_metrics(scores, labels, 0.5)

        self.assertEqual(metrics["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(metrics["false_positive"], 1)
        self.assertEqual(metrics["false_negative"], 1)
        self.assertAlmostEqual(metrics["precision_forged"], 0.5)
        self.assertAlmostEqual(metrics["recall_forged"], 0.5)
        self.assertAlmostEqual(metrics["specificity_genuine"], 0.5)

    def test_threshold_meets_recall_target_and_prefers_precision(self):
        scores = np.asarray([0.1, 0.7, 0.3, 0.8])
        labels = np.asarray([0, 0, 1, 1])

        selected = _choose_threshold(scores, labels, 0.5)

        self.assertGreaterEqual(selected["recall_forged"], 0.5)
        self.assertAlmostEqual(selected["precision_forged"], 1.0)
        self.assertEqual(selected["false_positive"], 0)

    def test_source_group_bootstrap_is_reproducible_and_reports_uncertainty(self):
        scores = np.asarray([0.05, 0.4, 0.2, 0.8, 0.65, 0.9, 0.3, 0.7])
        labels = np.asarray([0, 0, 1, 1, 0, 1, 0, 1])
        groups = ["g1", "g1", "g2", "g2", "g3", "g3", "g4", "g4"]

        first = _bootstrap_by_group(scores, labels, groups, 0.5, 30, 73)
        second = _bootstrap_by_group(scores, labels, groups, 0.5, 30, 73)

        self.assertTrue(first["available"])
        self.assertEqual(first, second)
        self.assertEqual(first["iterations"], 30)
        self.assertEqual(first["source_group_count"], 4)
        self.assertIn("p2_5", first["threshold_interval"])


if __name__ == "__main__":
    unittest.main()
