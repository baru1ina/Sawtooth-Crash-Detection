import unittest
from unittest.mock import patch

import numpy as np

from src.detection.ml.annotation import ui


class AnnotationViewportTest(unittest.TestCase):
    def test_axis_range_validation(self):
        self.assertEqual(ui._valid_axis_range([0.1, 0.2]), (0.1, 0.2))
        self.assertIsNone(ui._valid_axis_range([0.2, 0.1]))
        self.assertIsNone(ui._valid_axis_range([0.1, float("nan")]))

    def test_natural_y_ranges_include_padding(self):
        ranges = ui._natural_y_ranges(
            {"SXR": (np.array([0.0, 1.0]), np.array([2.0, 4.0]))}
        )
        self.assertEqual(ranges["SXR"], (1.9, 4.1))

    def test_figure_receives_persisted_ranges_and_constraints(self):
        figure, _ = ui._build_figure(
            {
                "SXR": (np.array([0.0, 0.1]), np.array([1.0, 2.0])),
                "Ip": (np.array([0.0, 0.1]), np.array([3.0, 4.0])),
            },
            {"shot_id": "sht1", "events": [], "reviewed_intervals_s": []},
            [],
            display_range=(0.02, 0.08),
            allowed_x_range=(0.01, 0.09),
            y_ranges={"SXR": (0.5, 2.5), "Ip": (2.5, 4.5)},
            plot_token="viewport-token",
        )

        self.assertEqual(figure.layout.xaxis.range, (0.02, 0.08))
        self.assertEqual(figure.layout.xaxis.minallowed, 0.01)
        self.assertEqual(figure.layout.xaxis.maxallowed, 0.09)
        self.assertEqual(figure.layout.yaxis.range, (0.5, 2.5))
        self.assertEqual(figure.layout.yaxis2.range, (2.5, 4.5))
        self.assertEqual(
            figure.layout.meta["sxr_viewport_token"], "viewport-token"
        )

    def test_browser_viewport_is_copied_to_persistent_fields(self):
        state_key = "expert.json::sht1"
        listener_key = ui._plot_viewport_listener_key(state_key)
        session_state = {
            listener_key: {
                "viewport": {
                    "sequence": 7,
                    "x_range": [0.12, 0.24],
                    "y_ranges": {"SXR": [-2.0, 3.0]},
                    "active_y_channel": "SXR",
                }
            }
        }

        with patch.object(ui.st, "session_state", session_state):
            ui._consume_plot_viewport(state_key, ("SXR",))

        self.assertEqual(session_state[f"display_start::{state_key}"], 0.12)
        self.assertEqual(session_state[f"display_end::{state_key}"], 0.24)
        self.assertEqual(session_state[f"display_y_min::{state_key}::SXR"], -2.0)
        self.assertEqual(session_state[f"display_y_max::{state_key}::SXR"], 3.0)

if __name__ == "__main__":
    unittest.main()
