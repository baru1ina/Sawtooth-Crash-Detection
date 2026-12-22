import unittest
from types import SimpleNamespace

import numpy as np

from config.channels import (
    CORE_DIAGNOSTICS_FEATURE_PROFILE,
    CORE_MHD_PRECURSORS_FEATURE_PROFILE,
    FULL_FEATURE_PROFILE,
    REFERENCE_SXR_FEATURE_PROFILE,
)
from src.detection.ml.multichannel_features import (
    FeatureSchema,
    MultichannelFeatureBuilder,
)
from src.preprocessing.alignment import (
    AlignedChannel,
    AlignedSignalSet,
    missing_aligned_channel,
)


def prepared_shot(
    present_name=None,
    present_values=None,
    present_mask=None,
    reverse_channels=False,
):
    dt = 0.1e-3
    time = np.arange(201, dtype=float) * dt
    reference = np.sin(2.0 * np.pi * time / 4e-3)
    reference[100:] -= 1.5
    channels = {}
    for diagnostic in FULL_FEATURE_PROFILE.channels:
        if diagnostic.name == present_name:
            values = np.asarray(present_values, dtype=float)
            mask = (
                np.ones(len(time), dtype=bool)
                if present_mask is None
                else np.asarray(present_mask, dtype=bool)
            )
            channels[diagnostic.name] = AlignedChannel(
                name=diagnostic.name,
                time=time,
                values=values,
                valid_mask=mask,
                source_dt=dt,
                method="linear",
                source_present=True,
                resampled=False,
            )
        else:
            channels[diagnostic.name] = missing_aligned_channel(
                diagnostic.name,
                time,
            )
    if reverse_channels:
        channels = dict(reversed(list(channels.items())))
    return SimpleNamespace(
        reference_signal=reference,
        channel_signals={"SXR 50 mkm": reference},
        aligned_signals=AlignedSignalSet(time=time, channels=channels),
        feature_profile=FULL_FEATURE_PROFILE.name,
        dt=dt,
        estimated_period=4e-3,
    )


class MultichannelFeatureBuilderTest(unittest.TestCase):
    def setUp(self):
        self.builder = MultichannelFeatureBuilder(FULL_FEATURE_PROFILE)
        self.channel_name = "D-alfa нижний купол"
        self.values = np.zeros(201, dtype=float)
        self.values[100] = 4.0
        self.values[101] = 2.0

    def test_schema_is_fixed_unique_and_round_trips(self):
        schema = self.builder.schema

        self.assertEqual(schema.schema_version, 3)
        self.assertEqual(schema.profile_name, "full")
        self.assertEqual(schema.n_features, 224)
        self.assertEqual(len(schema.feature_names), len(set(schema.feature_names)))
        self.assertEqual(FeatureSchema.from_dict(schema.to_dict()), schema)

    def test_experiment_profiles_have_expected_feature_counts(self):
        reference = MultichannelFeatureBuilder(REFERENCE_SXR_FEATURE_PROFILE)
        core = MultichannelFeatureBuilder(CORE_DIAGNOSTICS_FEATURE_PROFILE)
        precursors = MultichannelFeatureBuilder(
            CORE_MHD_PRECURSORS_FEATURE_PROFILE
        )

        self.assertEqual(reference.schema.n_features, 16)
        self.assertEqual(core.schema.n_features, 160)
        self.assertEqual(precursors.schema.n_features, 184)
        self.assertEqual(self.builder.schema.n_features, 224)

    def test_reference_sxr_profile_needs_no_aligned_diagnostics(self):
        prepared = prepared_shot()
        prepared.aligned_signals = None
        prepared.feature_profile = CORE_DIAGNOSTICS_FEATURE_PROFILE.name
        builder = MultichannelFeatureBuilder(REFERENCE_SXR_FEATURE_PROFILE)

        vector = builder.build(prepared, candidate_index=100)

        self.assertEqual(vector.shape, (16,))
        self.assertTrue(
            all(
                name.startswith("sxr__")
                for name in builder.schema.feature_names
            )
        )

    def test_mhd_precursor_profile_detects_precrash_oscillation_growth(self):
        channel_name = "МГД быстрый зонд рад."
        dt = 0.1e-3
        time = np.arange(201, dtype=float) * dt
        values = np.zeros(201, dtype=float)
        phase = 2.0 * np.pi * 2500.0 * time
        values[65:84] = 0.2 * np.sin(phase[65:84])
        values[84:98] = np.linspace(0.2, 2.0, 14) * np.sin(phase[84:98])
        prepared = prepared_shot(channel_name, values)
        prepared.feature_profile = CORE_MHD_PRECURSORS_FEATURE_PROFILE.name
        builder = MultichannelFeatureBuilder(CORE_MHD_PRECURSORS_FEATURE_PROFILE)

        features = builder.as_dict(builder.build(prepared, candidate_index=100))
        prefix = "channel__mhd_fast_radial__"
        self.assertGreater(features[prefix + "precursor_log_rms_ratio"], 0.0)
        self.assertGreater(features[prefix + "precursor_envelope_growth"], 0.0)
        self.assertGreater(
            features[prefix + "precursor_spectral_concentration"],
            0.0,
        )
        self.assertGreater(
            features["group__mhd_precursor__growth_support_fraction"],
            0.0,
        )

        changed_after_crash = values.copy()
        changed_after_crash[100:] = 1e6
        changed = prepared_shot(channel_name, changed_after_crash)
        changed.feature_profile = CORE_MHD_PRECURSORS_FEATURE_PROFILE.name
        changed_features = builder.as_dict(builder.build(changed, candidate_index=100))
        for suffix in (
            "precursor_log_rms_ratio",
            "precursor_envelope_growth",
            "precursor_spectral_concentration",
            "precursor_frequency_period",
            "precursor_log_mode_amplitude_ratio",
        ):
            self.assertEqual(features[prefix + suffix], changed_features[prefix + suffix])

    def test_builder_describes_positive_d_alpha_peak(self):
        prepared = prepared_shot(self.channel_name, self.values)

        vector = self.builder.build(prepared, candidate_index=100)
        features = self.builder.as_dict(vector)

        self.assertEqual(vector.shape, (self.builder.schema.n_features,))
        self.assertFalse(np.any(np.isinf(vector)))
        self.assertEqual(
            features["channel__dalpha_lower_dome__coverage"],
            1.0,
        )
        self.assertGreater(
            features["channel__dalpha_lower_dome__positive_peak_z"],
            0.0,
        )
        self.assertGreater(
            features["channel__dalpha_lower_dome__peak_prominence_z"],
            0.0,
        )
        self.assertEqual(
            features["channel__dalpha_lower_dome__peak_offset_period"],
            0.0,
        )
        self.assertGreater(features["group__d_alpha__peak_support_fraction"], 0.0)
        self.assertTrue(np.isfinite(features["sxr__physics_score"]))

    def test_missing_channels_keep_shape_and_are_not_turned_into_zeroes(self):
        prepared = prepared_shot()

        vector = self.builder.build(prepared, candidate_index=100)
        features = self.builder.as_dict(vector)

        self.assertEqual(vector.shape, (224,))
        self.assertEqual(features["channel__mhd_outer__coverage"], 0.0)
        self.assertTrue(np.isnan(features["channel__mhd_outer__signed_extremum_z"]))
        self.assertEqual(features["group__mhd__coverage"], 0.0)
        self.assertTrue(np.isnan(features["group__mhd__median_abs_extremum_z"]))

    def test_mhd_and_fduk_describe_both_extremum_polarities(self):
        for channel_name, sign in (
            ("МГД быстрый зонд рад.", 1.0),
            ("ФДУК  2 (обзорный)", -1.0),
        ):
            with self.subTest(channel=channel_name):
                values = np.zeros(201, dtype=float)
                values[99] = 2.0 * sign
                values[100] = 5.0 * sign
                values[101] = 2.0 * sign
                prepared = prepared_shot(channel_name, values)

                features = self.builder.as_dict(
                    self.builder.build(prepared, candidate_index=100)
                )
                key = next(
                    channel.key
                    for channel in FULL_FEATURE_PROFILE.channels
                    if channel.name == channel_name
                )
                prefix = f"channel__{key}__"
                self.assertEqual(
                    np.sign(features[prefix + "signed_extremum_z"]),
                    sign,
                )
                self.assertGreater(
                    features[prefix + "extremum_prominence_z"],
                    0.0,
                )
                self.assertGreater(
                    features[prefix + "derivative_reversal_period"],
                    0.0,
                )
                self.assertEqual(
                    features[prefix + "extremum_offset_period"],
                    0.0,
                )

    def test_mapping_order_does_not_change_vector_or_schema(self):
        normal = prepared_shot(self.channel_name, self.values)
        reversed_mapping = prepared_shot(
            self.channel_name,
            self.values,
            reverse_channels=True,
        )

        normal_vector = self.builder.build(normal, candidate_index=100)
        reversed_vector = self.builder.build(reversed_mapping, candidate_index=100)

        np.testing.assert_allclose(
            normal_vector,
            reversed_vector,
            equal_nan=True,
        )

    def test_invalid_samples_do_not_affect_channel_features(self):
        clean = self.values.copy()
        with_outlier = clean.copy()
        with_outlier[95] = 1e12
        mask = np.ones(201, dtype=bool)
        mask[95] = False

        clean_features = self.builder.as_dict(
            self.builder.build(
                prepared_shot(self.channel_name, clean, mask),
                candidate_index=100,
            )
        )
        outlier_features = self.builder.as_dict(
            self.builder.build(
                prepared_shot(self.channel_name, with_outlier, mask),
                candidate_index=100,
            )
        )

        prefix = "channel__dalpha_lower_dome__"
        for suffix in (
            "positive_peak_z",
            "peak_prominence_z",
            "positive_area_z",
            "rise_slope_period",
            "peak_offset_period",
        ):
            self.assertEqual(
                clean_features[prefix + suffix],
                outlier_features[prefix + suffix],
            )

    def test_profile_mismatch_is_rejected(self):
        prepared = prepared_shot()
        prepared.feature_profile = "different_profile"

        with self.assertRaisesRegex(ValueError, "does not match"):
            self.builder.build(prepared, candidate_index=100)

    def test_multisxr_proposal_evidence_enters_fixed_schema(self):
        prepared = prepared_shot()
        evidence = {
            "source_channels": ["SXR 50 mkm", "SXR 15 мкм"],
            "source_methods": ["posr", "cpd_raw"],
            "source_scores": [1e14, 3.0],
            "proposal_count": 3,
            "time_spread_s": 20e-6,
        }

        features = self.builder.as_dict(
            self.builder.build(prepared, 100, proposal_evidence=evidence)
        )

        self.assertEqual(features["proposal__source_channel_count"], 2.0)
        self.assertEqual(features["proposal__method_count"], 2.0)
        self.assertEqual(features["proposal__proposal_count"], 3.0)
        self.assertTrue(np.isfinite(features["proposal__median_log_source_score"]))
        self.assertAlmostEqual(features["proposal__time_spread_period"], 0.005)

    def test_auxiliary_sxr_shape_and_source_support_enter_same_row(self):
        prepared = prepared_shot()
        auxiliary = prepared.reference_signal.copy()
        auxiliary[100:] += 3.0
        prepared.channel_signals["SXR 80 mkm"] = auxiliary
        evidence = {
            "source_channels": ["SXR 80 mkm"],
            "source_channel_methods": {"SXR 80 mkm": ["cpd_raw"]},
        }

        vector = self.builder.build(prepared, 100, proposal_evidence=evidence)
        features = self.builder.as_dict(vector)

        self.assertEqual(vector.shape, (224,))
        self.assertEqual(features["sxr_channel__SXR 80 mkm__present"], 1.0)
        self.assertEqual(features["sxr_channel__SXR 80 mkm__proposed"], 1.0)
        self.assertEqual(features["sxr_channel__SXR 80 mkm__proposed_posr"], 0.0)
        self.assertEqual(features["sxr_channel__SXR 80 mkm__proposed_cpd"], 1.0)
        self.assertGreater(features["sxr_channel__SXR 80 mkm__median_delta_z"], 0.0)
        self.assertEqual(features["sxr_channel__SXR 50 mkm__proposed"], 0.0)
        self.assertEqual(features["sxr_channel__SXR 27 мкм__present"], 0.0)
        self.assertTrue(np.isnan(features["sxr_channel__SXR 27 мкм__median_delta_z"]))

    def test_sxr_shape_is_invariant_to_signal_mapping_order(self):
        prepared = prepared_shot()
        prepared.channel_signals["SXR 80 mkm"] = -prepared.reference_signal
        forward = self.builder.build(prepared, 100)
        prepared.channel_signals = dict(reversed(list(prepared.channel_signals.items())))
        backward = self.builder.build(prepared, 100)
        np.testing.assert_allclose(forward, backward, equal_nan=True)


if __name__ == "__main__":
    unittest.main()
