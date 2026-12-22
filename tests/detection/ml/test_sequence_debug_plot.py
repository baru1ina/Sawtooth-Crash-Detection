import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from src.visualization.ml_sequence_debug import (
    classify_context_effects,
    plot_sequence_context_debug,
)


class SequenceDebugClassificationTest(unittest.TestCase):
    def setUp(self):
        self.audit = [
            {"time_s": 0.1000, "base_probability": 0.90, "probability": 0.10},
            {"time_s": 0.2000, "base_probability": 0.85, "probability": 0.20},
            {"time_s": 0.3000, "base_probability": 0.95, "probability": 0.90},
            {"time_s": 0.4000, "base_probability": 0.20, "probability": 0.10},
        ]

    def test_classifies_eliminated_false_and_wrongly_suppressed_true_events(self):
        markers = classify_context_effects(
            self.audit,
            final_event_times_s=(0.3000,),
            expert_event_times_s=(0.2000, 0.5000),
            probability_threshold=0.70,
        )

        self.assertEqual(markers.eliminated_false_peak_times_s, (0.1000,))
        self.assertEqual(
            markers.wrongly_suppressed_true_event_times_s,
            (0.2000,),
        )

    def test_plot_is_written_without_showing_a_window(self):
        time = np.linspace(0.0, 0.6, 601)
        signal = np.sin(2.0 * np.pi * 20.0 * time)
        prepared = SimpleNamespace(
            shot=SimpleNamespace(
                time=time,
                signals=signal[:, None],
                channel_names=["SXR 50 mkm"],
            ),
            channel_name="SXR 50 mkm",
            time_plasma=time,
            reference_signal=signal,
            mask=np.ones(len(time), dtype=bool),
        )

        with tempfile.TemporaryDirectory() as directory:
            output = plot_sequence_context_debug(
                prepared,
                self.audit,
                final_event_times_s=(0.3000,),
                expert_event_times_s=(0.2000, 0.5000),
                probability_threshold=0.70,
                shot_id="sht-test",
                output_dir=directory,
                show=False,
            )

            self.assertEqual(output.parent, Path(directory))
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
