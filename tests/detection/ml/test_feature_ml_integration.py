import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import joblib
import numpy as np

from src.detection.ml.models.feature_ml_detector import FeatureMLCrashDetector
from src.detection.ml.experiments.sequence_reranker import SEQUENCE_FEATURE_NAMES
from src.detection.ml.multichannel_features import MultichannelFeatureBuilder
from config.channels import REFERENCE_SXR_FEATURE_PROFILE
from src.detection.ml.train.feature_classifier import (
    extract_feature_rows,
    save_feature_dataset,
    save_model,
)
from src.detection.utils.common import CrashCandidate
from src.detection.ml_pipeline import detect_on_shot
from src.detection.utils.pipeline_utils import PreparedShot
from tests.detection.ml.test_multichannel_features import prepared_shot


class FixedProbabilityModel:
    def predict_proba(self, X):
        probability = np.full(len(X), 0.8, dtype=float)
        return np.column_stack([1.0 - probability, probability])


class IncreasingProbabilityModel:
    def predict_proba(self, X):
        probability = np.linspace(0.6, 0.9, len(X), dtype=float)
        return np.column_stack([1.0 - probability, probability])


class CenterProbabilityModel:
    def predict_proba(self, X):
        probability = np.array([0.7, 0.9, 0.7], dtype=float)[:len(X)]
        return np.column_stack([1.0 - probability, probability])


class LowProbabilityModel:
    def predict_proba(self, X):
        probability = np.full(len(X), 0.2, dtype=float)
        return np.column_stack([1.0 - probability, probability])


class VeryLowProbabilityModel:
    def predict_proba(self, X):
        probability = np.full(len(X), 0.05, dtype=float)
        return np.column_stack([1.0 - probability, probability])


class FixedProposalDetector:
    def detect_candidates(self, _signal, **_kwargs):
        return [
            CrashCandidate(
                index=10,
                score=1.0,
                channel="SXR 50 mkm",
                method="test",
            )
        ]


class LoggerStub:
    def __init__(self):
        self.warnings = []

    def info(self, _message):
        pass

    def warning(self, message):
        self.warnings.append(message)

    def newline(self, _count=1):
        pass


class FeatureMLIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.builder = MultichannelFeatureBuilder()
        self.prepared = prepared_shot()
        self.prepared.feature_profile = self.builder.profile.name
        self.prepared.time_plasma = np.arange(201, dtype=float) * self.prepared.dt
        self.prepared.channel_name = "SXR 50 mkm"
        self.prepared.period_map = None
        self.prepared.saw_mask = None
        self.prepared.channel_signals = {
            "SXR 50 mkm": self.prepared.reference_signal
        }

    @staticmethod
    def evidence():
        return {
            "source_channels": ["SXR 50 mkm"],
            "source_methods": ["test"],
            "source_scores": [1.0],
            "proposal_count": 1,
            "time_spread_s": 0.0,
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def report(self):
        return {
            "schema_version": 1,
            "backend": "test",
            "random_state": 42,
            "feature_schema": self.builder.schema.to_dict(),
            "selected_threshold": 0.5,
            "candidate_config": {
                "downsample": 10,
                "threshold": 3.0,
                "min_distance_factor": 0.45,
                "proposal_source": "posr",
                "cpd_penalty": 3.0,
                "cpd_model": "rbf",
                "proposal_channels": ["SXR 50 mkm"],
                "coincidence_window_s": 0.15e-3,
                "event_merge_window_s": 0.50e-3,
                "plateau_level_fraction": 0.8,
                "plateau_hold_s": 0.5e-3,
            },
        }

    def candidate(self):
        return SimpleNamespace(
            plasma_index=100,
            time_s=float(self.prepared.time_plasma[100]),
            label=1,
            closest_teacher_time_s=float(self.prepared.time_plasma[100]),
            metadata=self.evidence(),
        )

    def rows(self):
        shot = SimpleNamespace(
            shot_id="test_shot",
            relative_path="test_shot.SHT",
            channel="SXR 50 mkm",
            estimated_period_s=self.prepared.estimated_period,
            status="candidates_built",
            category="easy",
            teacher_event_count=1,
            candidates=(self.candidate(),),
        )
        return extract_feature_rows(
            (shot,),
            self.root,
            downsample=10,
            logger=LoggerStub(),
            prepare_shot=lambda **_kwargs: self.prepared,
            feature_builder=self.builder,
        )

    def detector(self, model_path, downsample=10):
        return FeatureMLCrashDetector(
            dt=self.prepared.dt * downsample,
            downsample=downsample,
            model_path=model_path,
            proposal_detector=FixedProposalDetector(),
        )

    def sequence_artifact(self, path, sequence_model=None):
        joblib.dump(
            {
                "status": "experimental_not_for_runtime",
                "feature_profile": self.builder.profile.name,
                "base_model": FixedProbabilityModel(),
                "sequence_model": sequence_model or LowProbabilityModel(),
                "base_feature_names": list(self.builder.schema.feature_names),
                "sequence_feature_names": list(SEQUENCE_FEATURE_NAMES),
                "selected_threshold": 0.5,
                "event_selected_threshold": 0.75,
            },
            path,
        )
        return path

    def fallback_artifact(self, path, model=None, threshold=0.5):
        builder = MultichannelFeatureBuilder(REFERENCE_SXR_FEATURE_PROFILE)
        report = self.report()
        report["feature_schema"] = builder.schema.to_dict()
        report["selected_threshold"] = threshold
        return save_model(
            model or FixedProbabilityModel(),
            report,
            path,
            effective_dt=self.prepared.dt * 10,
            feature_builder=builder,
        )

    def test_training_and_runtime_build_identical_vector(self):
        rows = self.rows()
        model_path = save_model(
            FixedProbabilityModel(),
            self.report(),
            self.root / "model.joblib",
            effective_dt=self.prepared.dt * 10,
        )
        detector = self.detector(model_path)
        runtime_matrix = detector.candidate_feature_matrix(
            self.prepared,
            [CrashCandidate(index=10, meta=self.evidence())],
            period=self.prepared.estimated_period,
        )

        np.testing.assert_allclose(rows.X, runtime_matrix, equal_nan=True)
        self.assertEqual(rows.X.shape, (1, 160))
        self.assertEqual(detector.detect(self.prepared).tolist(), [10])
        self.assertEqual(detector.detect(self.prepared, min_channels=2).tolist(), [])

    def test_sequence_runtime_applies_second_level_and_calibrated_threshold(self):
        model_path = save_model(
            FixedProbabilityModel(),
            self.report(),
            self.root / "model.joblib",
            effective_dt=self.prepared.dt * 10,
        )
        sequence_path = self.sequence_artifact(self.root / "sequence.joblib")
        detector = FeatureMLCrashDetector(
            dt=self.prepared.dt * 10,
            downsample=10,
            model_path=model_path,
            proposal_detector=FixedProposalDetector(),
            sequence_model_path=sequence_path,
        )

        self.assertEqual(detector.probability_threshold, 0.75)
        self.assertEqual(detector.detect(self.prepared).tolist(), [])
        audit = detector.audit_records()
        self.assertEqual(audit[0]["base_probability"], 0.8)
        self.assertEqual(audit[0]["probability"], 0.2)

    def test_sxr_fallback_rescues_only_very_low_primary_probability(self):
        model_path = save_model(
            VeryLowProbabilityModel(),
            self.report(),
            self.root / "model.joblib",
            effective_dt=self.prepared.dt * 10,
        )
        fallback_path = self.fallback_artifact(self.root / "fallback.joblib")
        detector = FeatureMLCrashDetector(
            dt=self.prepared.dt * 10,
            downsample=10,
            model_path=model_path,
            proposal_detector=FixedProposalDetector(),
            fallback_model_path=fallback_path,
        )

        self.assertEqual(detector.detect(self.prepared).tolist(), [10])
        audit = detector.audit_records()[0]
        self.assertEqual(audit["primary_probability"], 0.05)
        self.assertEqual(audit["fallback_probability"], 0.8)
        self.assertEqual(audit["probability"], 0.8)
        self.assertEqual(audit["route"], "reference_sxr_fallback")
        self.assertEqual(audit["decision"], "selected")

    def test_sxr_fallback_does_not_review_probability_above_trigger(self):
        model_path = save_model(
            LowProbabilityModel(),
            self.report(),
            self.root / "model.joblib",
            effective_dt=self.prepared.dt * 10,
        )
        fallback_path = self.fallback_artifact(self.root / "fallback.joblib")
        detector = FeatureMLCrashDetector(
            dt=self.prepared.dt * 10,
            downsample=10,
            model_path=model_path,
            proposal_detector=FixedProposalDetector(),
            fallback_model_path=fallback_path,
            fallback_trigger_probability=0.10,
        )

        self.assertEqual(detector.detect(self.prepared).tolist(), [])
        audit = detector.audit_records()[0]
        self.assertEqual(audit["primary_probability"], 0.2)
        self.assertEqual(audit["fallback_probability"], 0.8)
        self.assertEqual(audit["route"], "rejected")

    def test_sxr_fallback_can_rescue_a_sequence_rejection(self):
        model_path = save_model(
            FixedProbabilityModel(),
            self.report(),
            self.root / "model.joblib",
            effective_dt=self.prepared.dt * 10,
        )
        sequence_path = self.sequence_artifact(
            self.root / "sequence.joblib",
            sequence_model=VeryLowProbabilityModel(),
        )
        fallback_path = self.fallback_artifact(self.root / "fallback.joblib")
        detector = FeatureMLCrashDetector(
            dt=self.prepared.dt * 10,
            downsample=10,
            model_path=model_path,
            proposal_detector=FixedProposalDetector(),
            sequence_model_path=sequence_path,
            fallback_model_path=fallback_path,
        )

        self.assertEqual(detector.detect(self.prepared).tolist(), [10])
        audit = detector.audit_records()[0]
        self.assertEqual(audit["base_probability"], 0.8)
        self.assertEqual(audit["primary_probability"], 0.05)
        self.assertEqual(audit["route"], "reference_sxr_fallback")

    def test_sxr_fallback_rejects_a_diagnostic_profile(self):
        model_path = save_model(
            FixedProbabilityModel(),
            self.report(),
            self.root / "model.joblib",
            effective_dt=self.prepared.dt * 10,
        )

        with self.assertRaisesRegex(ValueError, "SXR-only reference_sxr"):
            FeatureMLCrashDetector(
                dt=self.prepared.dt * 10,
                downsample=10,
                model_path=model_path,
                fallback_model_path=model_path,
            )

    def test_absolute_merge_keeps_candidates_outside_its_window(self):
        model_path = save_model(
            FixedProbabilityModel(),
            self.report(),
            self.root / "model.joblib",
            effective_dt=self.prepared.dt * 10,
        )
        detector = self.detector(model_path)
        detector.model = IncreasingProbabilityModel()
        detector.event_merge_window_s = 1.5 * detector.dt
        self.prepared.estimated_period = 10e-3
        proposals = [
            CrashCandidate(index=index, score=1.0, meta=self.evidence())
            for index in (10, 12)
        ]

        with patch(
            "src.detection.ml.models.feature_ml_detector.collect_multisxr_candidates",
            return_value=proposals,
        ):
            self.assertEqual(
                detector.detect(self.prepared).tolist(),
                [10, 12],
            )

    def test_absolute_merge_collapses_a_local_candidate_cloud(self):
        model_path = save_model(
            FixedProbabilityModel(),
            self.report(),
            self.root / "model.joblib",
            effective_dt=self.prepared.dt * 10,
        )
        detector = self.detector(model_path)
        detector.model = IncreasingProbabilityModel()
        detector.event_merge_window_s = 1.5 * detector.dt
        self.prepared.estimated_period = 10e-3
        proposals = [
            CrashCandidate(index=index, score=1.0, meta=self.evidence())
            for index in (10, 11)
        ]

        with patch(
            "src.detection.ml.models.feature_ml_detector.collect_multisxr_candidates",
            return_value=proposals,
        ):
            self.assertEqual(detector.detect(self.prepared).tolist(), [11])

    def test_adaptive_nms_keeps_best_point_from_a_local_cloud(self):
        model_path = save_model(
            FixedProbabilityModel(),
            self.report(),
            self.root / "model.joblib",
            effective_dt=self.prepared.dt * 10,
        )
        detector = self.detector(model_path)
        detector.model = CenterProbabilityModel()
        detector.event_merge_window_s = 1.5 * detector.dt
        proposals = [
            CrashCandidate(index=index, score=1.0, meta=self.evidence())
            for index in (10, 11, 12)
        ]

        with patch(
            "src.detection.ml.models.feature_ml_detector.collect_multisxr_candidates",
            return_value=proposals,
        ):
            self.assertEqual(detector.detect(self.prepared).tolist(), [11])
            audit = detector.audit_records()
            self.assertEqual(
                [record["decision"] for record in audit],
                ["suppressed_by_merge", "selected", "suppressed_by_merge"],
            )
            self.assertEqual(audit[0]["suppressed_by_index"], 11)
            self.assertEqual(audit[2]["suppressed_by_index"], 11)

    def test_auxiliary_sxr_features_match_between_training_and_runtime(self):
        auxiliary = self.prepared.reference_signal.copy()
        auxiliary[100:] *= -1.0
        self.prepared.channel_signals["SXR 80 mkm"] = auxiliary
        rows = self.rows()
        model_path = save_model(
            FixedProbabilityModel(),
            self.report(),
            self.root / "model.joblib",
            effective_dt=self.prepared.dt * 10,
        )
        runtime = self.detector(model_path).candidate_feature_matrix(
            self.prepared,
            [CrashCandidate(index=10, meta=self.evidence())],
            period=self.prepared.estimated_period,
        )

        np.testing.assert_allclose(rows.X, runtime, equal_nan=True)
        features = self.builder.as_dict(runtime[0])
        self.assertEqual(features["sxr_channel__SXR 80 mkm__present"], 1.0)

    def test_feature_npz_contains_current_schema(self):
        rows = self.rows()
        output = save_feature_dataset(rows, rows, self.root / "features.npz")

        with np.load(output) as dataset:
            self.assertEqual(dataset["X_train"].shape, (1, 160))
            self.assertEqual(int(dataset["feature_schema_version"]), 3)
            self.assertEqual(len(dataset["feature_names"]), 160)
            self.assertEqual(dataset["train_label_sources"].tolist(), ["wavelet"])

    def test_old_model_is_rejected_without_using_it(self):
        path = self.root / "old.joblib"
        joblib.dump({"model": FixedProbabilityModel()}, path)

        with self.assertRaisesRegex(ValueError, "not a current feature-ML"):
            self.detector(path)

    def test_wrong_downsample_is_rejected(self):
        path = save_model(
            FixedProbabilityModel(),
            self.report(),
            self.root / "model.joblib",
            effective_dt=self.prepared.dt * 10,
        )

        with self.assertRaisesRegex(ValueError, "downsample"):
            self.detector(path, downsample=5)

    def test_proposal_settings_are_loaded_from_model(self):
        path = save_model(
            FixedProbabilityModel(),
            self.report(),
            self.root / "model.joblib",
            effective_dt=self.prepared.dt * 10,
        )

        detector = FeatureMLCrashDetector(
            dt=self.prepared.dt * 10,
            downsample=10,
            model_path=path,
        )

        self.assertEqual(detector.proposal_config["proposal_source"], "posr")
        self.assertEqual(detector.proposal_config["threshold"], 3.0)
        self.assertEqual(detector.event_merge_window_s, 0.50e-3)

    def test_event_merge_window_is_loaded_and_overridable(self):
        path = save_model(
            FixedProbabilityModel(),
            self.report(),
            self.root / "model.joblib",
            effective_dt=self.prepared.dt * 10,
        )
        default_detector = self.detector(path)
        overridden_detector = FeatureMLCrashDetector(
            dt=self.prepared.dt * 10,
            downsample=10,
            model_path=path,
            proposal_detector=FixedProposalDetector(),
            event_merge_window_s=0.10e-3,
        )

        self.assertEqual(default_detector.event_merge_window_s, 0.50e-3)
        self.assertEqual(overridden_detector.event_merge_window_s, 0.10e-3)

    def test_ml_runner_receives_full_prepared_shot(self):
        class DetectorStub:
            def detect(self, prepared, **_kwargs):
                assert prepared.aligned_signals is not None
                return np.array([10], dtype=int)

            def detect_candidates(self, prepared, **_kwargs):
                assert prepared.aligned_signals is not None
                return [
                    CrashCandidate(index=10, channel=prepared.channel_name, score=1.0)
                ]

        channel_signals = {
            "SXR 50 mkm": self.prepared.reference_signal,
            "SXR 15 мкм": self.prepared.reference_signal,
        }
        prepared = PreparedShot(
            shot=SimpleNamespace(
                channel_names=["SXR 50 mkm", "SXR 80 mkm"],
            ),
            filename="test.SHT",
            channel_name="SXR 50 mkm",
            time_plasma=self.prepared.time_plasma,
            reference_signal=self.prepared.reference_signal,
            channel_signals=channel_signals,
            dt=self.prepared.dt,
            estimated_period=self.prepared.estimated_period,
            mask=np.ones(len(self.prepared.time_plasma), dtype=bool),
            aligned_signals=self.prepared.aligned_signals,
            feature_profile=self.prepared.feature_profile,
            channel_snr={"SXR 50 mkm": 10.0, "SXR 80 mkm": 3.0},
            saw_mask=np.zeros(len(self.prepared.time_plasma), dtype=bool),
        )
        with patch(
            "src.detection.ml_pipeline.prepare_shot_for_detection",
            return_value=prepared,
        ) as prepare_mock, patch(
            "src.detection.ml_pipeline.load_feature_ml_payload",
            return_value={
                "downsample": 10,
                "feature_map_profile": "full",
                "proposal_config": {
                    "proposal_channels": ["SXR 50 mkm", "SXR 15 мкм"],
                    "plateau_level_fraction": 0.8,
                    "plateau_hold_s": 0.5e-3,
                },
            },
        ), patch(
            "src.detection.ml_pipeline._make_ml_detector",
            return_value=DetectorStub(),
        ), patch("src.detection.ml_pipeline.plot_with_crashes") as plot_mock:
            single = detect_on_shot(
                source_dir=str(self.root),
                filename="test.SHT",
                logger=LoggerStub(),
                model_path="unused.joblib",
                plot=False,
            )
            voted = detect_on_shot(
                source_dir=str(self.root),
                filename="test.SHT",
                logger=LoggerStub(),
                model_path="unused.joblib",
                multichannel=True,
                min_channels=2,
                plot=False,
            )
            display_logger = LoggerStub()
            detect_on_shot(
                source_dir=str(self.root),
                filename="test.SHT",
                logger=display_logger,
                channel_name="SXR 80 mkm",
                model_path="unused.joblib",
                plot=True,
            )
            self.assertFalse(display_logger.warnings)
            self.assertEqual(
                plot_mock.call_args.kwargs["channel_name"], "SXR 80 mkm"
            )

            prepared.channel_snr["SXR 80 mkm"] = 1.0
            noisy_logger = LoggerStub()
            detect_on_shot(
                source_dir=str(self.root),
                filename="test.SHT",
                logger=noisy_logger,
                channel_name="SXR 80 mkm",
                model_path="unused.joblib",
                plot=True,
            )
            self.assertEqual(
                plot_mock.call_args.kwargs["channel_name"], "SXR 50 mkm"
            )
            self.assertTrue(any(
                "SNR=1.00" in warning and "SXR 50 mkm" in warning
                for warning in noisy_logger.warnings
            ))

        np.testing.assert_allclose(single, [self.prepared.time_plasma[100]])
        np.testing.assert_allclose(voted, [self.prepared.time_plasma[100]])
        self.assertTrue(prepare_mock.call_args.kwargs["auto_reference_sxr"])
        self.assertTrue(
            prepare_mock.call_args.kwargs["enable_plasma_plateau_gate"]
        )
        self.assertEqual(prepare_mock.call_args.kwargs["minimum_snr"], 2.0)

    def test_candidate_time_mismatch_is_rejected(self):
        bad = self.candidate()
        bad.time_s += 1e-3
        shot = SimpleNamespace(
            shot_id="test_shot",
            relative_path="test_shot.SHT",
            channel="SXR 50 mkm",
            estimated_period_s=self.prepared.estimated_period,
            status="candidates_built",
            category="easy",
            teacher_event_count=1,
            candidates=(bad,),
        )

        with self.assertRaisesRegex(ValueError, "Candidate time does not match"):
            extract_feature_rows(
                (shot,),
                self.root,
                downsample=10,
                logger=LoggerStub(),
                prepare_shot=lambda **_kwargs: self.prepared,
            )


if __name__ == "__main__":
    unittest.main()
