import unittest

import numpy as np

from src.detection.ml.experiments.event_threshold_calibration import (
    CalibrationShot,
    evaluate_event_threshold,
    select_event_threshold,
)
from src.detection.utils.common import CrashCandidate


def candidate(index, time_s, probability):
    return CrashCandidate(
        index=index,
        time=time_s,
        score=probability,
        meta={"ml_probability": probability},
    )


class EventThresholdCalibrationTest(unittest.TestCase):
    def test_counts_final_merged_events_instead_of_raw_candidates(self):
        shot = CalibrationShot(
            shot_id="sht1",
            dt=0.1e-3,
            downsample=1,
            candidates=(
                candidate(10, 0.0010, 0.9),
                candidate(11, 0.0011, 0.8),
                candidate(30, 0.0030, 0.7),
            ),
            event_times_s=(0.0010,),
            uncertain_times_s=(),
            period_map=None,
            confidence_map=None,
        )
        metrics = evaluate_event_threshold((shot,), 0.5)
        self.assertEqual(metrics["detections"], 2)
        self.assertEqual(metrics["matched"], 1)
        self.assertEqual(metrics["false_positives"], 1)

    def test_uncertain_region_is_neither_positive_nor_false(self):
        shot = CalibrationShot(
            shot_id="sht1",
            dt=0.1e-3,
            downsample=1,
            candidates=(candidate(20, 0.0020, 0.9),),
            event_times_s=(),
            uncertain_times_s=(0.0020,),
            period_map=None,
            confidence_map=None,
        )
        metrics = evaluate_event_threshold((shot,), 0.5)
        self.assertEqual(metrics["detections"], 0)
        self.assertEqual(metrics["false_positives"], 0)

    def test_selector_uses_event_f1(self):
        shot = CalibrationShot(
            shot_id="sht1",
            dt=0.1e-3,
            downsample=1,
            candidates=(
                candidate(10, 0.0010, 0.9),
                candidate(30, 0.0030, 0.4),
            ),
            event_times_s=(0.0010,),
            uncertain_times_s=(),
            period_map=None,
            confidence_map=None,
        )
        threshold, _ = select_event_threshold(
            (shot,), np.asarray([0.3, 0.5, 0.95])
        )
        self.assertEqual(threshold, 0.5)

    def test_selector_respects_minimum_event_recall(self):
        shot = CalibrationShot(
            shot_id="sht1",
            dt=0.1e-3,
            downsample=1,
            candidates=(
                candidate(10, 0.0010, 0.9),
                candidate(30, 0.0030, 0.6),
                candidate(50, 0.0050, 0.55),
            ),
            event_times_s=(0.0010, 0.0030),
            uncertain_times_s=(),
            period_map=None,
            confidence_map=None,
        )
        threshold, _ = select_event_threshold(
            (shot,),
            np.asarray([0.5, 0.7]),
            minimum_event_recall=1.0,
        )
        self.assertEqual(threshold, 0.5)


if __name__ == "__main__":
    unittest.main()
