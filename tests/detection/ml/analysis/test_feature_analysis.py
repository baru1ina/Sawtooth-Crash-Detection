import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from src.detection.ml.analysis.feature_analysis import (
    analyze_feature_model,
    feature_metadata,
    split_feature_name,
)


class FeatureAnalysisTest(unittest.TestCase):
    def test_feature_names_are_assigned_to_physical_groups(self):
        names = [
            "sxr__normal_drop",
            "sxr_channel__SXR 50 mkm__median_delta_z",
            "proposal__source_channel_count",
            "channel__mhd_outer__signed_extremum_z",
            "group__mhd__coverage",
        ]
        metadata = feature_metadata(
            names,
            [{"key": "mhd_outer", "name": "MHD", "group": "mhd"}],
        )
        self.assertEqual(
            metadata["group"].tolist(),
            [
                "reference_sxr",
                "sxr_channel:SXR 50 mkm",
                "proposal",
                "diagnostic:mhd",
                "diagnostic:mhd",
            ],
        )
        self.assertEqual(split_feature_name(names[0])["measurement"], "normal_drop")

    def test_end_to_end_analysis_writes_all_outputs(self):
        random = np.random.default_rng(7)
        X = random.normal(size=(160, 5))
        X[:, 1] = X[:, 0]
        y = (X[:, 0] + 0.2 * X[:, 2] > 0).astype(int)
        X_train, X_validation = X[:110], X[110:]
        y_train, y_validation = y[:110], y[110:]
        names = np.asarray(
            [
                "sxr__normal_drop",
                "sxr__post_minus_pre_mean",
                "proposal__source_channel_count",
                "channel__mhd_outer__signed_extremum_z",
                "group__mhd__coverage",
            ]
        )
        model = HistGradientBoostingClassifier(max_iter=20, random_state=3).fit(
            X_train, y_train
        )

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            model_path = root / "model.joblib"
            features_path = root / "features.npz"
            output_dir = root / "analysis"
            joblib.dump(
                {
                    "model": model,
                    "feature_map_profile": "full",
                    "feature_schema": {"feature_names": names.tolist()},
                    "diagnostic_channels": [
                        {"key": "mhd_outer", "name": "MHD", "group": "mhd"}
                    ],
                },
                model_path,
            )
            np.savez_compressed(
                features_path,
                X_train=X_train,
                y_train=y_train,
                X_validation=X_validation,
                y_validation=y_validation,
                feature_names=names,
                feature_profile=np.asarray("full"),
            )

            report = analyze_feature_model(
                model_path,
                features_path,
                output_dir,
                n_repeats=1,
                n_jobs=1,
                correlation_threshold=0.95,
                min_pair_samples=10,
                heatmap_max_features=4,
            )

            self.assertEqual(report["profile"], "full")
            self.assertEqual(report["validation_shape"], [50, 5])
            for output in report["outputs"].values():
                self.assertTrue(Path(output).is_file(), output)

            strong = (output_dir / "strong_correlations.csv").read_text(
                encoding="utf-8"
            )
            self.assertIn("sxr__normal_drop", strong)
            self.assertIn("sxr__post_minus_pre_mean", strong)


if __name__ == "__main__":
    unittest.main()
