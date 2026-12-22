import unittest

import numpy as np

from src.detection.ml.analysis.domain_shift import (
    finite_fraction,
    match_candidate_labels,
    permutation_ap_importance,
    proposal_event_recall,
    robust_median_shift,
)


class DomainShiftDiagnosticsTest(unittest.TestCase):
    def test_candidate_matching_uses_event_tolerance(self):
        labels = match_candidate_labels(
            np.asarray([0.1000, 0.1002, 0.1020]),
            np.asarray([0.1001]),
            tolerance_s=0.0003,
        )
        np.testing.assert_array_equal(labels, [1, 1, 0])

    def test_proposal_recall_counts_unique_events(self):
        recall = proposal_event_recall(
            np.asarray([0.1000, 0.1001, 0.1020]),
            np.asarray([0.1000, 0.1021]),
            tolerance_s=0.0003,
        )
        self.assertEqual(recall, 1.0)

    def test_robust_shift_is_measured_in_reference_iqr(self):
        reference = np.asarray([[0.0], [1.0], [2.0], [3.0]])
        values = np.asarray([[2.5], [3.5]])
        shift = robust_median_shift(reference, values)
        self.assertAlmostEqual(float(shift[0]), 1.0)

    def test_finite_fraction_exposes_missing_diagnostics(self):
        values = np.asarray([[1.0, np.nan], [2.0, 3.0]])
        np.testing.assert_allclose(finite_fraction(values), [1.0, 0.5])

    def test_permutation_importance_identifies_predictive_column(self):
        class Model:
            def predict_proba(self, X):
                probability = np.asarray(X[:, 0], dtype=float)
                return np.column_stack([1.0 - probability, probability])

        X = np.asarray([[0.05, 0.1], [0.10, 0.9], [0.90, 0.2], [0.95, 0.8]])
        y = np.asarray([0, 0, 1, 1])
        importance = permutation_ap_importance(Model(), X, y, n_repeats=8)
        self.assertGreater(importance[0], importance[1])


if __name__ == "__main__":
    unittest.main()
