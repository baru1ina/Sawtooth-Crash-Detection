import importlib
import inspect
import unittest
from unittest.mock import Mock, patch

from config.path import (
    DEFAULT_EXPERT_LABELS_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_PSEUDO_LABELS_PATH,
    feature_ml_artifact_paths,
    feature_profile_comparison_path,
)
from src.detection.ml.train.feature_ml_pipeline import train_feature_ml_from_pseudo_labels


class ArtifactPathsTest(unittest.TestCase):
    def test_pipeline_resolves_source_specific_artifact_names(self):
        parameters = inspect.signature(train_feature_ml_from_pseudo_labels).parameters
        self.assertEqual(parameters["pseudo_labels_path"].default, DEFAULT_PSEUDO_LABELS_PATH)
        self.assertEqual(parameters["expert_labels_path"].default, DEFAULT_EXPERT_LABELS_PATH)
        self.assertIsNone(parameters["candidates_output"].default)
        self.assertIsNone(parameters["features_output"].default)
        self.assertIsNone(parameters["model_output"].default)
        self.assertIsNone(parameters["metrics_output"].default)
        self.assertEqual(
            feature_ml_artifact_paths("cpd", "catboost"),
            {
                "candidates": "data/dataset/feature_ml_candidates_cpd.json",
                "features": "data/dataset/feature_candidates_cpd_core_mhd_precursors.npz",
                "model": "data/model_data/feature_ml_cpd_catboost_core_mhd_precursors.joblib",
                "metrics": "data/model_data/metrics/feature_ml_metrics_cpd_catboost_core_mhd_precursors.json",
            },
        )

        self.assertEqual(
            feature_ml_artifact_paths(
                "posr",
                "sklearn_hgb",
                "core_mhd_precursors",
            )["model"],
            "data/model_data/feature_ml_posr_sklearn_hgb_"
            "core_mhd_precursors.joblib",
        )
        self.assertEqual(
            feature_profile_comparison_path("posr", "sklearn_hgb"),
            "data/process/feature_profile_comparison_posr_sklearn_hgb.json",
        )

    def test_main_training_uses_default_and_custom_model_paths(self):
        runner = importlib.import_module("main")
        with patch.object(runner, "setup_logger", return_value=Mock()), patch(
            "src.detection.ml.train.feature_ml_pipeline.train_feature_ml_from_pseudo_labels"
        ) as train:
            runner.main(mode="train", method="feature_ml")
            self.assertIsNone(train.call_args.kwargs["model_output"])
            self.assertEqual(train.call_args.kwargs["proposal_source"], "posr")
            self.assertEqual(train.call_args.kwargs["downsample"], 5)
            self.assertEqual(train.call_args.kwargs["posr_threshold"], 1.0)
            self.assertEqual(train.call_args.kwargs["event_merge_window_s"], 0.5e-3)
            self.assertEqual(
                train.call_args.kwargs["feature_profile"],
                "core_mhd_precursors",
            )

            runner.main(
                mode="train",
                method="feature_ml",
                model_path="custom.joblib",
                ml_proposal_source="hybrid",
            )
            self.assertEqual(train.call_args.kwargs["model_output"], "custom.joblib")
            self.assertEqual(train.call_args.kwargs["proposal_source"], "hybrid")

    def test_ml_detection_uses_default_and_custom_model_paths(self):
        runner = importlib.import_module("main")
        detector = Mock()
        with patch.object(runner, "setup_logger", return_value=Mock()), patch.object(
            runner, "SHTLoader"
        ), patch.dict(runner.DETECTION_METHODS, {"feature_ml": detector}):
            runner.main(
                mode="detect",
                method="feature_ml",
                files_channels=[("shot.SHT", None)],
                plot=False,
            )
            self.assertEqual(detector.call_args.kwargs["model_path"], DEFAULT_MODEL_PATH)
            self.assertNotIn("proposal_source", detector.call_args.kwargs)

            runner.main(
                mode="detect",
                method="feature_ml",
                model_path="custom.joblib",
                files_channels=[("shot.SHT", None)],
                plot=False,
            )
            self.assertEqual(detector.call_args.kwargs["model_path"], "custom.joblib")


if __name__ == "__main__":
    unittest.main()
