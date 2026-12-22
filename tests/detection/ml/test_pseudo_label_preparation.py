import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from config.path import IP_CHANNEL
from src.detection.ml.train.candidate_dataset import FeatureMLCandidateConfig, label_candidates
from src.detection.ml.train.manifest import ShotRecord
from src.detection.ml.train.pseudo_labels import (
    PseudoLabelEvent,
    PseudoLabeledShot,
    WaveletLabelConfig,
    _label_records,
    label_prepared_shot,
)
from src.detection.utils.common import CrashCandidate
from src.detection.utils.pipeline_utils import prepare_shot_for_detection
from src.io.shot import Shot


class LoggerStub:
    def __init__(self):
        self.warnings = []

    def info(self, _message):
        pass

    def warning(self, message):
        self.warnings.append(message)

    def error(self, _message):
        pass

    def newline(self, _count=1):
        pass


class PseudoLabelPreparationTest(unittest.TestCase):
    @staticmethod
    def shot(plasma_amplitude):
        rng = np.random.default_rng(42)
        time = np.arange(1000, dtype=float) * 1e-6
        sxr = rng.normal(0.0, 0.1, len(time))
        sxr[200:801] *= plasma_amplitude
        signals = np.column_stack([np.ones(len(time)), sxr])
        return Shot(time, signals, [IP_CHANNEL, "SXR 50 mkm"])

    def prepare(self, shot, require_sawtooth, minimum_snr):
        logger = LoggerStub()
        with patch(
            "src.detection.utils.pipeline_utils.SHTLoader.load_shot",
            return_value=shot,
        ), patch(
            "src.detection.utils.pipeline_utils.detect_plasma_interval",
            return_value=(200e-6, 800e-6),
        ), patch(
            "src.detection.utils.pipeline_utils.detect_sawtooth_hybrid",
            return_value=(False, None, None, None, None),
        ):
            prepared = prepare_shot_for_detection(
                source_dir="unused",
                filename="shot.SHT",
                logger=logger,
                channel_name="SXR 50 mkm",
                channels=["SXR 50 mkm"],
                require_sawtooth=require_sawtooth,
                minimum_snr=minimum_snr,
            )
        return prepared, logger

    def test_acf_rejection_does_not_discard_high_snr_training_shot(self):
        shot = self.shot(plasma_amplitude=10.0)
        prepared, _ = self.prepare(shot, require_sawtooth=False, minimum_snr=2.0)
        self.assertIsNotNone(prepared)
        self.assertAlmostEqual(prepared.estimated_period, 3e-3)

        old_behavior, _ = self.prepare(shot, require_sawtooth=True, minimum_snr=None)
        self.assertIsNone(old_behavior)

    def test_snr_only_check_still_discards_low_snr_shot(self):
        prepared, logger = self.prepare(
            self.shot(plasma_amplitude=1.0),
            require_sawtooth=False,
            minimum_snr=2.0,
        )
        self.assertIsNone(prepared)
        self.assertTrue(any("SNR-only" in message for message in logger.warnings))

    def test_pseudo_label_generator_requests_automatic_multichannel_preparation(self):
        requests = []

        def prepare_shot(**kwargs):
            requests.append(kwargs)
            return None

        records = (ShotRecord("shot", "hard", "hard/shot.SHT"),)
        labeled = _label_records(
            records,
            source_dir="unused",
            logger=LoggerStub(),
            config=WaveletLabelConfig(),
            prepare_shot=prepare_shot,
            detector_factory=lambda *_args: None,
            debug=False,
        )
        self.assertEqual(labeled[0].status, "skipped_preprocessing")
        self.assertEqual(requests[0]["channel_name"], "SXR 15 мкм")
        self.assertFalse(requests[0]["require_sawtooth"])
        self.assertTrue(requests[0]["auto_reference_sxr"])
        self.assertEqual(requests[0]["minimum_snr"], 2.0)
        self.assertNotIn("enable_plasma_plateau_gate", requests[0])
        self.assertGreater(len(requests[0]["channels"]), 1)

    def test_reference_can_be_selected_without_50_mkm(self):
        shot = self.shot(plasma_amplitude=1.0)
        strong = self.shot(plasma_amplitude=10.0).signals[:, 1]
        shot.signals = np.column_stack([shot.signals, strong])
        shot.channel_names.append("SXR 80 mkm")
        with patch(
            "src.detection.utils.pipeline_utils.SHTLoader.load_shot",
            return_value=shot,
        ), patch(
            "src.detection.utils.pipeline_utils.detect_plasma_interval",
            return_value=(200e-6, 800e-6),
        ), patch(
            "src.detection.utils.pipeline_utils.detect_sawtooth_hybrid",
            return_value=(False, None, None, None, None),
        ):
            prepared = prepare_shot_for_detection(
                "unused", "shot.SHT", LoggerStub(),
                channels=["SXR 50 mkm", "SXR 80 mkm"],
                require_sawtooth=False,
                minimum_snr=2.0,
                auto_reference_sxr=True,
            )
        self.assertEqual(prepared.channel_name, "SXR 80 mkm")

    def test_missing_50_mkm_does_not_block_auto_reference(self):
        full = self.shot(plasma_amplitude=10.0)
        shot = Shot(
            full.time,
            full.signals,
            [IP_CHANNEL, "SXR 80 mkm"],
        )
        with patch(
            "src.detection.utils.pipeline_utils.SHTLoader.load_shot",
            return_value=shot,
        ), patch(
            "src.detection.utils.pipeline_utils.detect_plasma_interval",
            return_value=(200e-6, 800e-6),
        ), patch(
            "src.detection.utils.pipeline_utils.detect_sawtooth_hybrid",
            return_value=(False, None, None, None, None),
        ):
            prepared = prepare_shot_for_detection(
                "unused", "shot.SHT", LoggerStub(),
                channel_name="SXR 50 mkm",
                channels=["SXR 50 mkm", "SXR 80 mkm"],
                require_sawtooth=False,
                minimum_snr=2.0,
                auto_reference_sxr=True,
            )
        self.assertEqual(prepared.channel_name, "SXR 80 mkm")

    def test_notsaw_shot_never_gets_positive_wavelet_labels(self):
        prepared = SimpleNamespace(
            dt=1e-5, estimated_period=3e-3, channel_name="SXR 80 mkm",
            time_plasma=np.arange(1000) * 1e-5,
        )
        teacher = label_prepared_shot(
            ShotRecord("shot", "notSaw", "notSaw/shot.SHT"),
            prepared,
            WaveletLabelConfig(),
        )
        self.assertEqual(teacher.events, ())

    def test_teacher_keeps_multichannel_coincidences_and_drops_singletons(self):
        prepared = SimpleNamespace(
            dt=1e-5,
            estimated_period=3e-3,
            channel_name="SXR 15 мкм",
            channel_snr={
                "SXR 15 мкм": 8.0,
                "SXR 50 mkm": 9.0,
                "SXR 80 mkm": 7.0,
            },
            channel_signals={
                "SXR 15 мкм": np.zeros(2000),
                "SXR 50 mkm": np.zeros(2000),
                "SXR 80 mkm": np.zeros(2000),
            },
            time_plasma=np.arange(2000) * 1e-5,
            period_map=None,
            saw_mask=None,
        )

        class DetectorStub:
            def __init__(self):
                self.last_candidates = []

            def detect_candidates(self, _signal, channel, **_kwargs):
                positions = {
                    "SXR 15 мкм": [100],
                    "SXR 50 mkm": [101],
                    "SXR 80 mkm": [500],
                }
                return [
                    CrashCandidate(index=index, score=1.0, channel=channel)
                    for index in positions[channel]
                ]

        teacher = label_prepared_shot(
            ShotRecord("shot", "hard", "hard/shot.SHT"),
            prepared,
            WaveletLabelConfig(
                channels=("SXR 15 мкм", "SXR 50 mkm", "SXR 80 mkm"),
                downsample=1,
            ),
            detector_factory=lambda *_args: DetectorStub(),
        )
        self.assertEqual(teacher.channel, "SXR 15 мкм")
        self.assertEqual(len(teacher.events), 1)
        self.assertIn(teacher.events[0].time_s, (0.001, 0.00101))

    def test_every_non_teacher_proposal_is_negative(self):
        def event(index):
            return PseudoLabelEvent(index * 1e-5, 1.0)

        teacher = PseudoLabeledShot(
            shot_id="shot", category="hard", relative_path="hard/shot.SHT",
            status="labeled", channel="SXR 15 мкм",
            events=(event(500),),
        )
        prepared = SimpleNamespace(
            dt=1e-5, estimated_period=3e-3,
            time_plasma=np.arange(1000) * 1e-5,
        )
        proposals = [CrashCandidate(index=index, score=1.0) for index in (110, 500, 800)]
        with patch(
            "src.detection.ml.train.candidate_dataset.collect_multisxr_candidates",
            return_value=proposals,
        ):
            shot = label_candidates(
                teacher, prepared, FeatureMLCandidateConfig(downsample=1)
            )
        self.assertEqual(shot.ignored_candidate_count, 0)
        self.assertEqual([candidate.label for candidate in shot.candidates], [0, 1, 0])


if __name__ == "__main__":
    unittest.main()
