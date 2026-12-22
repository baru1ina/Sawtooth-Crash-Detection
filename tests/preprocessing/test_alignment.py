import unittest

import numpy as np

from src.io.shot import ChannelSignal, MultiRateShot
from src.preprocessing.alignment import (
    AlignedSignalSet,
    ChannelAlignmentSpec,
    align_channel,
    align_multirate_shot,
)


def channel(name, time, values):
    return ChannelSignal(name=name, time=np.asarray(time), values=np.asarray(values))


class AlignmentTest(unittest.TestCase):
    def test_exact_source_subset_uses_direct_path(self):
        source = channel("direct", [0.0, 1.0, 2.0, 3.0], [5.0, 6.0, 7.0, 8.0])

        aligned = align_channel(source, np.array([1.0, 2.0]))

        np.testing.assert_allclose(aligned.values, [6.0, 7.0])
        self.assertFalse(aligned.resampled)

    def test_linear_interpolation_from_slow_to_fast_grid(self):
        source = channel("slow", [0.0, 10e-6, 20e-6], [0.0, 10.0, 20.0])
        target = np.arange(0.0, 20.1e-6, 1e-6)

        aligned = align_channel(source, target)

        np.testing.assert_allclose(aligned.values, np.arange(21.0))
        self.assertTrue(np.all(aligned.valid_mask))
        self.assertEqual(aligned.coverage, 1.0)
        self.assertAlmostEqual(aligned.source_dt, 10e-6)
        self.assertAlmostEqual(aligned.target_dt, 1e-6)
        self.assertTrue(aligned.resampled)

    def test_linear_does_not_extrapolate(self):
        source = channel("signal", [0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
        target = np.array([-1.0, 0.0, 0.5, 2.0, 3.0])

        aligned = align_channel(source, target)

        np.testing.assert_allclose(
            aligned.values,
            [np.nan, 0.0, 0.5, 2.0, np.nan],
            equal_nan=True,
        )
        np.testing.assert_array_equal(
            aligned.valid_mask,
            [False, True, True, True, False],
        )

    def test_linear_respects_maximum_source_gap(self):
        source = channel("gapped", [0.0, 1.0, 10.0], [0.0, 1.0, 10.0])
        target = np.array([0.5, 1.0, 5.0, 10.0])
        spec = ChannelAlignmentSpec(method="linear", max_gap_s=2.0)

        aligned = align_channel(source, target, spec)

        np.testing.assert_allclose(
            aligned.values,
            [0.5, 1.0, np.nan, 10.0],
            equal_nan=True,
        )

    def test_linear_does_not_bridge_non_finite_value(self):
        source = channel("nan", [0.0, 1.0, 2.0], [0.0, np.nan, 2.0])
        target = np.array([0.0, 0.5, 1.0, 1.5, 2.0])

        aligned = align_channel(source, target)

        np.testing.assert_allclose(
            aligned.values,
            [0.0, np.nan, np.nan, np.nan, 2.0],
            equal_nan=True,
        )

    def test_nearest_uses_distance_limit_and_no_extrapolation(self):
        source = channel("state", [0.0, 10.0, 20.0], [0.0, 10.0, 20.0])
        target = np.array([-1.0, 4.0, 6.0, 15.0, 19.0, 21.0])
        spec = ChannelAlignmentSpec(method="nearest", max_gap_s=4.0)

        aligned = align_channel(source, target, spec)

        np.testing.assert_allclose(
            aligned.values,
            [np.nan, 0.0, 10.0, np.nan, 20.0, np.nan],
            equal_nan=True,
        )

    def test_previous_holds_value_with_age_limit(self):
        source = channel("program ", [0.0, 10.0, 20.0], [1.0, 2.0, 3.0])
        target = np.array([-1.0, 0.0, 4.0, 6.0, 10.0, 14.0, 20.0, 21.0])
        spec = ChannelAlignmentSpec(method="previous", max_gap_s=5.0)

        aligned = align_channel(source, target, spec)

        np.testing.assert_allclose(
            aligned.values,
            [np.nan, 1.0, 1.0, np.nan, 2.0, 2.0, 3.0, np.nan],
            equal_nan=True,
        )
        self.assertEqual(aligned.name, "program ")

    def test_group_alignment_preserves_order_and_marks_missing_channel(self):
        present = channel("present", [0.0, 1.0], [2.0, 3.0])
        shot = MultiRateShot(channels={"present": present}, shot_id="shot")
        target = np.array([0.0, 0.5, 1.0])

        result = align_multirate_shot(
            shot,
            target,
            ["missing", "present"],
            specs={"missing": ChannelAlignmentSpec(method="nearest")},
        )

        self.assertIsInstance(result, AlignedSignalSet)
        self.assertEqual(result.channel_names, ["missing", "present"])
        self.assertEqual(result.available_channel_names, ["present"])
        self.assertEqual(result.missing_channel_names, ["missing"])
        self.assertFalse(result.get_channel("missing").source_present)
        self.assertFalse(np.any(result.get_channel("missing").valid_mask))
        self.assertTrue(np.all(np.isnan(result.get_channel("missing").values)))

    def test_irregular_source_grid_is_supported(self):
        source = channel("irregular", [0.0, 1.0, 3.0], [0.0, 2.0, 6.0])
        target = np.array([0.0, 0.5, 2.0, 3.0])

        aligned = align_channel(source, target)

        np.testing.assert_allclose(aligned.values, [0.0, 1.0, 4.0, 6.0])

    def test_invalid_target_grid_is_rejected(self):
        source = channel("signal", [0.0, 1.0], [0.0, 1.0])
        invalid_targets = [
            np.array([]),
            np.array([0.0, 0.0]),
            np.array([0.0, np.nan]),
            np.array([[0.0, 1.0]]),
        ]
        for target in invalid_targets:
            with self.subTest(target=target), self.assertRaises(ValueError):
                align_channel(source, target)

    def test_unknown_channel_spec_is_rejected(self):
        source = channel("present", [0.0, 1.0], [0.0, 1.0])
        shot = MultiRateShot(channels={"present": source})

        with self.assertRaisesRegex(ValueError, "were not requested"):
            align_multirate_shot(
                shot,
                np.array([0.0, 1.0]),
                ["present"],
                specs={"other": ChannelAlignmentSpec()},
            )


if __name__ == "__main__":
    unittest.main()
