import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.detection.ml.multisxr_proposals import collect_multisxr_candidates
from src.detection.ml.models.hybrid_proposal_detector import FeatureMLProposalDetector
from src.detection.models.posr_detector import WaveletPOSRDetector
from src.detection.utils.common import CrashCandidate


class DetectorStub:
    def detect_candidates(self, _signal, channel, **_kwargs):
        if channel == "SXR 50 mkm":
            return [
                CrashCandidate(index=10, score=2.0, method="posr"),
                CrashCandidate(index=10, score=1.0, method="cpd_raw"),
            ]
        if channel == "SXR 15 мкм":
            return [CrashCandidate(index=11, score=3.0, method="posr")]
        if channel == "SXR 80 mkm":
            return [CrashCandidate(index=50, score=1.5, method="cpd_raw")]
        return []


class MultiSXRProposalTest(unittest.TestCase):
    def setUp(self):
        self.dt = 1e-6
        self.prepared = SimpleNamespace(
            dt=self.dt,
            estimated_period=3e-3,
            channel_name="SXR 50 mkm",
            reference_signal=np.zeros(1000),
            channel_signals={
                "SXR 50 mkm": np.zeros(1000),
                "SXR 15 мкм": np.zeros(1000),
                "SXR 80 mkm": np.zeros(1000),
            },
            time_plasma=np.arange(1000, dtype=float) * self.dt,
            period_map=None,
            saw_mask=None,
        )

    def collect(self, channels=None):
        return collect_multisxr_candidates(
            self.prepared,
            downsample=10,
            channels=channels or [
                "SXR 50 mkm",
                "SXR 15 мкм",
                "SXR 80 mkm",
            ],
            coincidence_window_s=0.15e-3,
            detector_factory=lambda _dt, _period: DetectorStub(),
        )

    def test_nearby_channels_merge_but_isolated_proposal_remains(self):
        merged = self.collect()

        self.assertEqual([candidate.index for candidate in merged], [10, 50])
        self.assertEqual(merged[0].meta["proposal_count"], 3)
        self.assertEqual(
            merged[0].meta["source_methods"],
            ["cpd_raw", "posr"],
        )
        self.assertEqual(
            merged[0].meta["source_channel_methods"],
            {"SXR 15 мкм": ["posr"], "SXR 50 mkm": ["cpd_raw", "posr"]},
        )
        self.assertAlmostEqual(merged[0].meta["time_spread_s"], 10e-6)
        self.assertEqual(merged[1].meta["source_channels"], ["SXR 80 mkm"])

    def test_missing_channel_is_skipped_without_changing_configured_order(self):
        merged = self.collect(["missing SXR", "SXR 50 mkm"])

        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].meta["source_channels"], ["SXR 50 mkm"])

    def test_source_evidence_can_enter_feature_vector(self):
        merged = self.collect()
        self.assertEqual(merged[0].time, self.prepared.time_plasma[100])
        self.assertEqual(merged[1].time, self.prepared.time_plasma[500])

    def test_reference_saw_mask_does_not_gate_auxiliary_proposals(self):
        self.prepared.saw_mask = np.zeros(1000, dtype=bool)

        class MaskAwareDetector(DetectorStub):
            def detect_candidates(self, signal, channel, active_mask=None, **kwargs):
                self_mask = active_mask
                if self_mask is not None and not self_mask[50]:
                    return []
                return super().detect_candidates(signal, channel, **kwargs)

        merged = collect_multisxr_candidates(
            self.prepared,
            downsample=10,
            channels=["SXR 80 mkm"],
            coincidence_window_s=0.15e-3,
            detector_factory=lambda _dt, _period: MaskAwareDetector(),
        )
        self.assertEqual(len(merged), 1)
        self.assertEqual(merged[0].meta["source_channels"], ["SXR 80 mkm"])

    def test_plasma_current_plateau_gates_startup_proposals(self):
        plateau_mask = np.zeros(1000, dtype=bool)
        plateau_mask[300:] = True
        self.prepared.plasma_plateau_mask = plateau_mask

        merged = self.collect()

        self.assertEqual([candidate.index for candidate in merged], [50])

    def test_invalid_window_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "coincidence_window_s"):
            collect_multisxr_candidates(
                self.prepared,
                downsample=10,
                channels=["SXR 50 mkm"],
                coincidence_window_s=0.0,
                detector_factory=lambda _dt, _period: DetectorStub(),
            )


class FeatureMLProposalDetectorTest(unittest.TestCase):
    @staticmethod
    def detector(source):
        posr = Mock()
        posr.detect_raw_candidates.return_value = [
            CrashCandidate(index=10, score=1.0, method="wavelet_posr_raw")
        ]
        cpd = Mock()
        cpd.detect_raw_candidates.return_value = [
            CrashCandidate(index=20, score=1.0, method="cpd_raw")
        ]
        return FeatureMLProposalDetector(source, posr, cpd), posr, cpd

    def test_posr_mode_uses_only_raw_posr(self):
        detector, posr, cpd = self.detector("posr")
        result = detector.detect_candidates(np.zeros(100), channel="SXR")
        self.assertEqual([candidate.method for candidate in result], ["wavelet_posr_raw"])
        posr.detect_raw_candidates.assert_called_once()
        cpd.detect_raw_candidates.assert_not_called()

    def test_cpd_mode_uses_only_raw_cpd(self):
        detector, posr, cpd = self.detector("cpd")
        result = detector.detect_candidates(np.zeros(100), channel="SXR")
        self.assertEqual([candidate.method for candidate in result], ["cpd_raw"])
        posr.detect_raw_candidates.assert_not_called()
        cpd.detect_raw_candidates.assert_called_once()

    def test_hybrid_mode_unions_both_raw_sources(self):
        detector, posr, cpd = self.detector("hybrid")
        result = detector.detect_candidates(np.zeros(100), channel="SXR")
        self.assertEqual(
            [candidate.method for candidate in result],
            ["wavelet_posr_raw", "cpd_raw"],
        )
        posr.detect_raw_candidates.assert_called_once()
        cpd.detect_raw_candidates.assert_called_once()

    def test_unknown_source_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unsupported proposal source"):
            self.detector("unknown")

    def test_raw_posr_bypasses_physics_filter_and_period_nms(self):
        detector = WaveletPOSRDetector(
            dt=1e-5,
            threshold=0.0,
            score_threshold=999.0,
            edge_margin=0.0,
        )
        response = np.zeros(200)
        weights = np.zeros(200)
        weights[25] = 5.0
        detector.core.transform = Mock(
            return_value=SimpleNamespace(signed_response=response, response_scale=1)
        )
        detector.compute_posr_weights = Mock(return_value=weights)

        with patch(
            "src.detection.models.posr_detector.score_crash_candidate",
            return_value=(1.0, "normal", {"jump_to_amp": 0.0}),
        ):
            filtered = detector.detect_candidates(np.zeros(200), period=3e-3)
            raw = detector.detect_raw_candidates(
                np.zeros(200),
                period=3e-3,
                active_mask=np.zeros(200, dtype=bool),
            )

        self.assertEqual(filtered, [])
        self.assertEqual(len(raw), 1)
        self.assertEqual(raw[0].index, 25)
        self.assertEqual(raw[0].method, "wavelet_posr_raw")
        self.assertTrue(raw[0].meta["raw_posr"])


if __name__ == "__main__":
    unittest.main()
