import numpy as np
import unittest

from src.detection.ml.experiments.event_threshold_calibration import CalibrationShot
from src.detection.utils.common import CrashCandidate
from src.visualization.scientific.metrics import (
    empirical_cdf, event_metrics, event_pr_sweep, match_events, threshold_events,
)


def candidate(index, probability):
    return CrashCandidate(index=index, time=index * 1e-4, score=probability,
                          direction="unknown", method="test",
                          meta={"base_ml_probability": probability,
                                "ml_probability": probability})


def shot(candidates=(), references=()):
    return CalibrationShot("sht1", 1e-4, 1, tuple(candidates), tuple(references), (), None, None)


class ScientificMetricsTests(unittest.TestCase):
    def test_matching_is_one_to_one_and_maximum_cardinality(self):
        matches = match_events([0.0, 0.0002], [0.0001], tolerance_s=0.0003)
        self.assertEqual(len(matches), 1)
        self.assertEqual(len({item.reference_index for item in matches}), 1)
        metrics = event_metrics([0.0, 0.0002], [0.0001], 0.0003)
        self.assertEqual((metrics.tp, metrics.fp, metrics.fn), (1, 1, 0))

    def test_threshold_and_event_pr_counts_empty_sets(self):
        item = shot([candidate(10, 0.9), candidate(30, 0.4)], [0.001])
        self.assertEqual(threshold_events(item, 0.5, "ml_probability", ((0.0, 1.0),)), (0.001,))
        rows = event_pr_sweep((item,), {"sht1": ((0.0, 1.0),)},
                              {"sht1": (0.001,)}, [0.5, 0.95], "ml_probability")
        self.assertEqual((rows[0]["TP"], rows[0]["FP"], rows[0]["FN"]), (1, 0, 0))
        self.assertEqual((rows[1]["TP"], rows[1]["FP"], rows[1]["FN"]), (0, 0, 1))
        self.assertEqual(rows, event_pr_sweep(
            (item,), {"sht1": ((0.0, 1.0),)}, {"sht1": (0.001,)},
            [0.5, 0.95], "ml_probability"
        ))

    def test_unreviewed_detections_are_not_false_positives(self):
        item = shot([candidate(10, 0.9), candidate(30, 0.9)])
        rows = event_pr_sweep((item,), {"sht1": ((0.0009, 0.0011),)},
                              {"sht1": ()}, [0.5], "ml_probability")
        self.assertEqual(rows[0]["FP"], 1)

    def test_ecdf_converts_seconds_to_microseconds(self):
        x, y = empirical_cdf([300e-6, 100e-6, 200e-6])
        np.testing.assert_allclose(x, [100, 200, 300])
        np.testing.assert_allclose(y, [1 / 3, 2 / 3, 1])

    def test_empty_candidates_and_no_expert_events_are_supported(self):
        metrics = event_metrics([], [])
        self.assertEqual((metrics.tp, metrics.fp, metrics.fn, metrics.f1), (0, 0, 0, 0.0))
        self.assertEqual(threshold_events(shot(), 0.5, "ml_probability", ((0, 1),)), ())
