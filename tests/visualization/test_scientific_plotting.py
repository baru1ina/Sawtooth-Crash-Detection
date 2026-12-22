from pathlib import Path
import tempfile
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.visualization.scientific.plotting import export_figure


class ScientificPlottingTests(unittest.TestCase):
    def test_export_pdf_svg_png(self):
        with tempfile.TemporaryDirectory() as directory:
            fig, ax = plt.subplots()
            ax.plot([0, 1], [0, 1])
            paths = export_figure(fig, Path(directory) / "figure", dpi=300)
            plt.close(fig)
            self.assertEqual({path.suffix for path in paths}, {".pdf", ".svg", ".png"})
            self.assertTrue(all(path.is_file() and path.stat().st_size > 0 for path in paths))
