import unittest

import numpy as np

from src.detection.ml.experiments.shot_rank_features import (
    _average_tie_ranks,
    _per_shot_ap_summary,
    augment_with_shot_percentiles,
    within_shot_percentile_features,
)


class ShotRankFeaturesTest(unittest.TestCase):
    def test_ties_receive_average_rank_and_missing_stays_missing(self):
        ranks = _average_tie_ranks(np.asarray([2.0, 1.0, 2.0, np.nan, 4.0]))
        np.testing.assert_allclose(ranks[[0, 1, 2, 4]], [0.5, 0.0, 0.5, 1.0])
        self.assertTrue(np.isnan(ranks[3]))

    def test_percentiles_are_calculated_independently_per_shot(self):
        X = np.asarray([[1.0], [2.0], [100.0], [50.0]])
        shot_ids = np.asarray(["a", "a", "b", "b"])
        ranks = within_shot_percentile_features(X, shot_ids)
        np.testing.assert_allclose(ranks[:, 0], [0.0, 1.0, 1.0, 0.0])

    def test_augmentation_keeps_raw_features(self):
        X = np.asarray([[1.0, 5.0], [2.0, 4.0]])
        augmented = augment_with_shot_percentiles(X, np.asarray(["a", "a"]))
        self.assertEqual(augmented.shape, (2, 4))
        np.testing.assert_allclose(augmented[:, :2], X)
        np.testing.assert_allclose(augmented[:, 2:], [[0.0, 1.0], [1.0, 0.0]])

    def test_invalid_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            within_shot_percentile_features(np.ones((2, 3)), np.asarray(["a"]))

    def test_per_shot_summary_does_not_mix_shots(self):
        labels = np.asarray([0, 1, 0, 1])
        baseline = np.asarray([0.8, 0.2, 0.7, 0.3])
        candidate = np.asarray([0.1, 0.9, 0.2, 0.8])
        summary = _per_shot_ap_summary(
            labels, baseline, candidate, np.asarray(["a", "a", "b", "b"])
        )
        self.assertEqual(summary["evaluated_shots"], 2)
        self.assertEqual(summary["improved_shots"], 2)


if __name__ == "__main__":
    unittest.main()
