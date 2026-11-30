import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

import modules.ui as ui  # noqa: E402


class FpsHelpersTest(unittest.TestCase):
    def test_ema_seeds_then_smooths(self):
        self.assertEqual(ui.ema_update(None, 30.0), 30.0)
        self.assertAlmostEqual(ui.ema_update(30.0, 20.0, 0.2), 28.0)

    def test_color_thresholds(self):
        green, yellow, red = ui.fps_color(24), ui.fps_color(15), ui.fps_color(14.9)
        self.assertEqual(len({green, yellow, red}), 3)
        self.assertEqual(ui.fps_color(60), green)
        self.assertEqual(ui.fps_color(23.9), yellow)

    def test_badge_draws_and_tolerates_tiny_frames(self):
        frame = np.full((120, 200, 3), 255, np.uint8)
        out = ui.draw_fps_badge(frame, 30.0, 12.0)
        self.assertLess(out[12:20, 12:20].mean(), 255)
        ui.draw_fps_badge(np.zeros((5, 5, 3), np.uint8), 30.0, 12.0)


if __name__ == "__main__":
    unittest.main()
