import unittest

import numpy as np

from src.preprocessing.plasma_detection import detect_plasma_plateau_mask


class PlasmaPlateauMaskTest(unittest.TestCase):
    def test_gate_opens_after_sustained_current_and_stays_open_on_ramp_down(self):
        ramp = np.linspace(0.2, 1.0, 400)
        plateau = np.ones(400)
        ramp_down = np.linspace(1.0, 0.2, 200)
        current = np.concatenate([ramp, plateau, ramp_down])

        mask, fraction, start = detect_plasma_plateau_mask(
            current,
            dt=10e-6,
            level_fraction=0.8,
            hold_s=0.2e-3,
        )

        self.assertIsNotNone(start)
        self.assertFalse(mask[0])
        self.assertTrue(mask[start])
        self.assertTrue(mask[-1])
        self.assertGreaterEqual(fraction[start], 0.8)

    def test_gate_remains_closed_without_plateau(self):
        current = np.linspace(0.0, 0.5, 100)
        mask, _fraction, start = detect_plasma_plateau_mask(
            current,
            dt=10e-6,
            level_fraction=0.99,
            hold_s=0.5e-3,
        )

        self.assertIsNone(start)
        self.assertFalse(np.any(mask))


if __name__ == "__main__":
    unittest.main()
