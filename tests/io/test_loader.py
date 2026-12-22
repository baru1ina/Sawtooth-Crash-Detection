import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.io.loader import SHTLoader


class LoggerStub:
    def __init__(self):
        self.warnings = []

    def info(self, _message):
        pass

    def warning(self, message):
        self.warnings.append(message)


class SHTLoaderTest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.sht_file = self.root / "shot.SHT"
        self.sht_file.touch()
        self.raw_channels = {
            "fast": {
                "x": np.array([0.0, 1e-6, 2e-6]),
                "y": np.array([1.0, 2.0, 3.0]),
                "comment": "fast diagnostic",
            },
            "slow": {
                "x": np.array([0.0, 10e-6, 20e-6]),
                "y": np.array([4.0, 5.0, 6.0]),
            },
            "program ": {
                "x": np.array([-8e-6, 0.0, 8e-6]),
                "y": np.array([7.0, 8.0, 9.0]),
            },
        }

    def tearDown(self):
        self.temp_dir.cleanup()

    def patched_ripper(self, raw_channels=None):
        raw_channels = self.raw_channels if raw_channels is None else raw_channels
        calls = []

        def read(_path, channels=None):
            calls.append(channels)
            if channels is None:
                return raw_channels
            return {name: raw_channels[name] for name in channels if name in raw_channels}

        return patch(
            "src.io.loader.shtRipper.ripper",
            SimpleNamespace(read=read),
        ), calls

    def loader(self, logger=None):
        return SHTLoader(str(self.root), logger or LoggerStub())

    def test_load_multirate_shot_preserves_native_grids(self):
        ripper_patch, _ = self.patched_ripper()
        with ripper_patch:
            shot = self.loader().load_multirate_shot(self.sht_file.name)

        self.assertEqual(shot.channel_names, ["fast", "slow", "program "])
        self.assertAlmostEqual(shot.get_channel("fast").dt, 1e-6)
        self.assertAlmostEqual(shot.get_channel("slow").dt, 10e-6)
        self.assertAlmostEqual(shot.get_channel("program ").dt, 8e-6)
        self.assertEqual(
            shot.get_channel("fast").metadata["comment"],
            "fast diagnostic",
        )

    def test_selective_loading_and_exact_channel_names(self):
        ripper_patch, calls = self.patched_ripper()
        with ripper_patch:
            channel = self.loader().load_channel(self.sht_file.name, "program ")

        self.assertEqual(channel.name, "program ")
        self.assertEqual(calls, [["program "]])

    def test_missing_requested_channel_is_skipped_when_others_exist(self):
        logger = LoggerStub()
        ripper_patch, _ = self.patched_ripper()
        with ripper_patch:
            shot = self.loader(logger).load_multirate_shot(
                self.sht_file.name,
                ["missing", "fast"],
            )

        self.assertEqual(shot.channel_names, ["fast"])
        self.assertEqual(len(logger.warnings), 1)

    def test_missing_only_requested_channel_raises(self):
        ripper_patch, _ = self.patched_ripper()
        with ripper_patch, self.assertRaisesRegex(ValueError, "No channels loaded"):
            self.loader().load_multirate_shot(self.sht_file.name, ["missing"])

    def test_legacy_loader_still_accepts_common_grid(self):
        raw = {
            "a": {"x": [0.0, 1.0], "y": [1.0, 2.0]},
            "b": {"x": [0.0, 1.0], "y": [3.0, 4.0]},
        }
        ripper_patch, _ = self.patched_ripper(raw)
        with ripper_patch:
            shot = self.loader().load_shot(self.sht_file.name, ["a", "b"])

        self.assertEqual(shot.channel_names, ["a", "b"])
        np.testing.assert_allclose(shot.signals, [[1.0, 3.0], [2.0, 4.0]])

    def test_legacy_loader_rejects_different_grids(self):
        ripper_patch, _ = self.patched_ripper()
        with ripper_patch, self.assertRaisesRegex(ValueError, "Time grid mismatch"):
            self.loader().load_shot(self.sht_file.name, ["fast", "slow"])

    def test_invalid_channel_data_has_clear_error(self):
        cases = [
            ({"x": [], "y": []}, "channel is empty"),
            ({"x": [0.0, 1.0], "y": [1.0]}, "length mismatch"),
            ({"x": [0.0, 0.0], "y": [1.0, 2.0]}, "strictly increasing"),
            ({"x": [0.0, np.nan], "y": [1.0, 2.0]}, "non-finite"),
        ]
        for channel, message in cases:
            with self.subTest(message=message):
                ripper_patch, _ = self.patched_ripper({"bad": channel})
                with ripper_patch, self.assertRaisesRegex(ValueError, message):
                    self.loader().load_channel(self.sht_file.name, "bad")

    def test_list_files_is_case_insensitive(self):
        (self.root / "upper.SHT").touch()
        (self.root / "lower.sht").touch()
        (self.root / "notes.txt").touch()
        (self.root / "folder.SHT").mkdir()

        self.assertEqual(
            sorted(self.loader().list_files()),
            ["lower.sht", "shot.SHT", "upper.SHT"],
        )


if __name__ == "__main__":
    unittest.main()
