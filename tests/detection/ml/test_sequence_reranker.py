import unittest

import numpy as np

from src.detection.ml.experiments.sequence_reranker import (
    ColumnSubsetClassifier,
    SEQUENCE_FEATURE_NAMES,
    _nonconstant_columns,
    _cascade_threshold,
    _without_rows,
    build_sequence_features,
    shot_series,
)


class SequenceRerankerTest(unittest.TestCase):
    def test_shot_series(self):
        self.assertEqual(shot_series("sht46719"), "467")
        self.assertEqual(shot_series("38810"), "388")

    def test_middle_candidate_receives_periodic_neighbor_support(self):
        features = build_sequence_features(
            np.asarray([0.9, 0.3, 0.8]),
            np.asarray(["sht1", "sht1", "sht1"]),
            np.asarray([0.100, 0.101, 0.102]),
            {"sht1": 0.001},
        )
        columns = {name: index for index, name in enumerate(SEQUENCE_FEATURE_NAMES)}
        self.assertAlmostEqual(features[1, columns["left_period_support"]], 0.9)
        self.assertAlmostEqual(features[1, columns["right_period_support"]], 0.8)
        self.assertAlmostEqual(features[1, columns["period_bridge_support"]], 0.8)
        self.assertAlmostEqual(features[1, columns["period_bridge_symmetry"]], 0.0)

    def test_missing_period_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Missing positive period"):
            build_sequence_features(
                np.asarray([0.5]),
                np.asarray(["sht1"]),
                np.asarray([0.1]),
                {},
            )

    def test_input_lengths_must_match(self):
        with self.assertRaisesRegex(ValueError, "equal length"):
            build_sequence_features(
                np.asarray([0.5]),
                np.asarray(["sht1", "sht1"]),
                np.asarray([0.1]),
                {"sht1": 0.001},
            )

    def test_nonconstant_columns_rejects_constant_and_all_nan_columns(self):
        keep = _nonconstant_columns(
            np.asarray([[1.0, np.nan, 2.0], [1.0, np.nan, 3.0]])
        )
        np.testing.assert_array_equal(keep, [False, False, True])

    def test_excluded_rows_are_removed_from_all_row_arrays(self):
        rows = {
            "X": np.arange(6).reshape(3, 2),
            "y": np.asarray([0, 1, 0]),
            "shot_ids": np.asarray(["a", "a", "b"]),
            "categories": np.asarray(["x", "x", "y"]),
            "times": np.asarray([0.1, 0.2, 0.3]),
            "sources": np.asarray(["expert", "expert", "wavelet"]),
            "feature_names": np.asarray(["f1", "f2"]),
            "feature_profile": "test",
        }
        filtered = _without_rows(rows, np.asarray([False, True, False]))
        np.testing.assert_array_equal(filtered["y"], [0, 0])
        np.testing.assert_array_equal(filtered["shot_ids"], ["a", "b"])
        self.assertEqual(filtered["feature_profile"], "test")

    def test_serialized_wrapper_uses_importable_module_name(self):
        self.assertEqual(
            ColumnSubsetClassifier.__module__,
            "src.detection.ml.experiments.sequence_types",
        )

    def test_safe_cascade_threshold_preserves_base_decisions(self):
        y = np.asarray([1, 1, 0, 0])
        base = np.asarray([0.9, 0.4, 0.2, 0.1])
        sequence = np.asarray([0.1, 0.95, 0.8, 0.2])
        threshold = _cascade_threshold(
            y,
            base,
            0.5,
            sequence,
            np.asarray(["sht1:0.1", "sht1:0.2", "", ""]),
            {"sht1": 2},
            np.asarray(["sht1"] * 4),
        )
        decisions = (base >= 0.5) | (sequence >= threshold)
        self.assertTrue(np.all(decisions[base >= 0.5]))
        np.testing.assert_array_equal(decisions, [True, True, False, False])


if __name__ == "__main__":
    unittest.main()
