import unittest

import numpy as np

from src.detection.ml.postprocessing import (
    adaptive_period_nms,
    statistical_gap_merge,
)
from src.detection.utils.common import CrashCandidate
from src.physics.autocorr_period import (
    build_period_confidence_map,
    sliding_autocorr_period,
)


class LoggerStub:
    def info(self, _message):
        pass


def candidate(index, probability):
    return CrashCandidate(
        index=index,
        score=probability,
        meta={"ml_probability": probability, "physics_score": 0.0},
    )


class AdaptivePostprocessingTest(unittest.TestCase):
    def test_short_local_period_keeps_neighbouring_real_events(self):
        periods = np.full(400, 1.0e-3)
        confidence = np.full(400, 0.8)
        candidates = [
            candidate(100, 0.90),
            candidate(125, 0.75),
            candidate(200, 0.85),
            candidate(225, 0.70),
        ]

        kept = adaptive_period_nms(
            candidates,
            dt=10e-6,
            period_map=periods,
            confidence_map=confidence,
            index_scale=1,
        )

        self.assertEqual([item.index for item in kept], [100, 200])
        self.assertTrue(all(
            item.meta["event_merge_radius_source"] == "local_period"
            for item in kept
        ))

    def test_default_radius_merges_two_sides_of_one_short_period_crash(self):
        periods = np.full(400, 1.0e-3)
        confidence = np.full(400, 0.8)
        candidates = [
            candidate(100, 0.90),
            candidate(145, 0.75),
            candidate(200, 0.85),
        ]

        kept = adaptive_period_nms(
            candidates,
            dt=10e-6,
            period_map=periods,
            confidence_map=confidence,
            index_scale=1,
        )

        self.assertEqual([item.index for item in kept], [100, 200])
        self.assertAlmostEqual(kept[0].meta["event_merge_radius_s"], 0.50e-3)
        self.assertEqual(
            candidates[1].meta["event_merge_suppressed_by_index"],
            100,
        )

    def test_untrusted_period_uses_fixed_fallback(self):
        periods = np.full(300, 8.0e-3)
        confidence = np.full(300, 0.1)
        candidates = [candidate(100, 0.90), candidate(130, 0.80)]

        kept = adaptive_period_nms(
            candidates,
            dt=10e-6,
            period_map=periods,
            confidence_map=confidence,
            index_scale=1,
            fallback_radius_s=0.35e-3,
        )

        self.assertEqual([item.index for item in kept], [100])
        self.assertEqual(kept[0].meta["event_merge_radius_source"], "fallback")

    def test_statistical_gap_separates_candidate_clouds(self):
        candidates = [
            candidate(index, 0.8 + index * 1e-5)
            for index in (10, 12, 14, 100, 103, 105)
        ]
        kept = statistical_gap_merge(candidates, dt=10e-6)
        self.assertEqual(len(kept), 2)

    def test_confidence_map_matches_supported_short_period_region(self):
        confidence = build_period_confidence_map(
            n_samples=100,
            times=np.array([25, 75]),
            periods=np.array([0.8e-3, 0.9e-3]),
            scores=np.array([0.8, 0.7]),
            min_period=0.5e-3,
            support_radius_samples=5,
            max_interp_gap_samples=60,
        )
        self.assertAlmostEqual(confidence[25], 0.8)
        self.assertAlmostEqual(confidence[75], 0.7)
        self.assertTrue(np.isnan(confidence[0]))

    def test_merge_confidence_can_retain_lower_period_boundary(self):
        confidence = build_period_confidence_map(
            n_samples=20,
            times=np.array([10]),
            periods=np.array([0.5e-3]),
            scores=np.array([0.9]),
            min_period=0.5e-3,
            include_boundary_periods=True,
        )
        self.assertAlmostEqual(confidence[10], 0.9)

    def test_sliding_acf_can_measure_sub_millisecond_period(self):
        dt = 10e-6
        period = 0.8e-3
        time = np.arange(4000) * dt
        signal = np.sin(2 * np.pi * time / period)
        _, periods, scores = sliding_autocorr_period(
            signal,
            LoggerStub(),
            dt,
            min_period=0.5e-3,
            max_period=3e-3,
        )
        valid = periods[scores > 0.3]
        self.assertGreater(len(valid), 0)
        self.assertAlmostEqual(float(np.median(valid)), period, delta=3 * dt)


if __name__ == "__main__":
    unittest.main()
