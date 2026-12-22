import unittest

from src.detection.ml.experiments.feature_profiles.compare import (
    _profile_summary,
    _render_markdown,
)


class FeatureProfileComparisonTest(unittest.TestCase):
    def test_summary_keeps_only_global_metrics(self):
        metrics = {
            "samples": 12,
            "positive_samples": 5,
            "negative_samples": 7,
            "precision": 0.75,
            "candidate_recall": 0.6,
            "specificity": 0.8,
            "f1": 2.0 / 3.0,
            "teacher_event_recall": 0.7,
            "average_precision": 0.72,
            "roc_auc": 0.81,
            "category": "must not leak into aggregate summary",
        }
        report = {
            "feature_schema": {"schema_version": 3},
            "feature_names": ["a", "b"],
            "selected_threshold": 0.42,
            "metrics_at_selected_threshold": {
                "train": metrics,
                "validation": metrics,
            },
            "validation_by_category": {"hard": metrics},
            "validation_by_shot": {"shot.SHT": metrics},
        }

        summary = _profile_summary("profile", report, {"model": "model.joblib"})

        self.assertEqual(summary["feature_count"], 2)
        self.assertNotIn("category", summary["validation"])
        self.assertNotIn("validation_by_category", summary)
        self.assertNotIn("validation_by_shot", summary)

    def test_markdown_renders_one_global_validation_row_per_profile(self):
        metrics = {
            "f1": 0.8,
            "precision": 0.9,
            "candidate_recall": 0.75,
            "specificity": 0.95,
            "teacher_event_recall": 0.7,
            "average_precision": 0.85,
            "roc_auc": 0.92,
        }
        markdown = _render_markdown(
            {
                "results": [
                    {
                        "profile": "core_mhd_precursors",
                        "feature_count": 184,
                        "selected_threshold": 0.4,
                        "validation": metrics,
                    }
                ]
            }
        )

        self.assertIn("core_mhd_precursors", markdown)
        self.assertIn("184", markdown)
        self.assertIn("без разбивки по категориям", markdown)


if __name__ == "__main__":
    unittest.main()
