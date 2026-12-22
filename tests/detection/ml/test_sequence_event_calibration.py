import unittest

import numpy as np

from src.detection.ml.experiments.sequence_event_calibration import (
    _probability_view,
    collect_sequence_validation_shots,
)
from src.detection.ml.experiments.event_threshold_calibration import CalibrationShot
from src.detection.utils.common import CrashCandidate


class SequenceEventCalibrationTest(unittest.TestCase):
    def test_public_collector_is_callable(self):
        self.assertTrue(callable(collect_sequence_validation_shots))
        self.assertTrue(np.isfinite(0.90))

    def test_probability_view_restores_embedded_base_probability(self):
        candidate = CrashCandidate(
            index=1,
            time=0.1,
            score=0.8,
            meta={"ml_probability": 0.8, "base_ml_probability": 0.3},
        )
        shot = CalibrationShot(
            shot_id="sht1",
            dt=1e-4,
            downsample=1,
            candidates=(candidate,),
            event_times_s=(),
            uncertain_times_s=(),
            period_map=None,
            confidence_map=None,
        )
        viewed = _probability_view((shot,), "base_ml_probability")
        self.assertEqual(viewed[0].candidates[0].score, 0.3)
        self.assertEqual(viewed[0].candidates[0].meta["ml_probability"], 0.3)


if __name__ == "__main__":
    unittest.main()
