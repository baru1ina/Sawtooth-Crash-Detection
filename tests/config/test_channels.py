import unittest

from config.channels import (
    CORE_DIAGNOSTICS_FEATURE_PROFILE,
    CORE_MHD_PRECURSORS_FEATURE_PROFILE,
    FEATURE_MAP_PROFILES,
    FULL_FEATURE_PROFILE,
    REFERENCE_SXR_FEATURE_PROFILE,
)


class DiagnosticChannelProfileTest(unittest.TestCase):
    def test_selected_profile_has_stable_unique_channel_order(self):
        profile = FULL_FEATURE_PROFILE

        self.assertEqual(profile.name, "full")
        self.assertEqual(len(profile.channel_names), 20)
        self.assertEqual(len(profile.channel_names), len(set(profile.channel_names)))
        self.assertEqual(profile.channel_names[0], "D-alfa нижний купол")
        self.assertEqual(
            profile.channel_names[-1],
            "Диамагнитный сигнал (новый инт.)",
        )

    def test_feature_map_profiles_are_explicit(self):
        self.assertEqual(
            tuple(FEATURE_MAP_PROFILES),
            (
                "reference_sxr",
                "core_diagnostics",
                "core_mhd_precursors",
                "full",
            ),
        )
        self.assertEqual(REFERENCE_SXR_FEATURE_PROFILE.groups, [])
        self.assertEqual(REFERENCE_SXR_FEATURE_PROFILE.channels, ())
        self.assertEqual(
            set(CORE_DIAGNOSTICS_FEATURE_PROFILE.groups),
            {"d_alpha", "mhd", "fduk"},
        )
        self.assertEqual(
            CORE_MHD_PRECURSORS_FEATURE_PROFILE.channels,
            CORE_DIAGNOSTICS_FEATURE_PROFILE.channels,
        )
        self.assertTrue(
            CORE_MHD_PRECURSORS_FEATURE_PROFILE.include_mhd_precursors
        )

    def test_profile_contains_all_selected_groups(self):
        groups = {channel.group for channel in FULL_FEATURE_PROFILE.channels}

        self.assertEqual(
            groups,
            {
                "d_alpha",
                "mhd",
                "fduk",
                "plasma_position",
                "voltage",
                "radiometer",
                "diamagnetic",
            },
        )

    def test_plasma_current_is_not_an_ml_feature_channel(self):
        self.assertFalse(
            any(
                channel.group == "plasma_current"
                for channel in FULL_FEATURE_PROFILE.channels
            )
        )


if __name__ == "__main__":
    unittest.main()
