import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from speech_emotion.train import create_run_directory, figures_due
from speech_emotion.reporting import render_curves


class RunDirectoryTests(unittest.TestCase):
    def test_intermediate_plot_only_writes_loss(self):
        history = [dict(epoch=i, mode="weighted", train_loss=.5, dev_loss=.6)
                   for i in range(1, 26)]
        with tempfile.TemporaryDirectory() as tmp:
            figures = Path(tmp) / "figures"
            figures.mkdir()
            render_curves(Path(tmp), history, include_ccc=False)
            self.assertEqual(list(figures.iterdir()), [figures / "loss_curves.png"])

    def test_figure_schedule(self):
        for epochs, expected in [(7, [7]), (50, [25, 50]), (53, [25, 50, 53])]:
            updates = [e for e in range(1, epochs + 1) if figures_due(e, epochs)]
            self.assertEqual(updates, expected)

    def test_simultaneous_runs(self):
        with tempfile.TemporaryDirectory() as tmp, patch("speech_emotion.train.datetime") as clock:
            clock.now.return_value = datetime(2026, 12, 15, 14, 30)
            with patch("speech_emotion.train.Path", return_value=Path(tmp) / "runs"):
                with ThreadPoolExecutor(max_workers=3) as pool:
                    paths = list(pool.map(lambda _: create_run_directory(None, "global", 7), range(3)))
            name = "2026-12-15_14-30-00_bilstm_global_seed7"
            self.assertEqual({p.name for p in paths}, {name, name + "_02", name + "_03"})
            self.assertTrue(all(p.is_dir() for p in paths))

    def test_synthetic_run_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("speech_emotion.train.Path", return_value=Path(tmp) / "runs"):
                path = create_run_directory(None, "weighted", 42, synthetic=True)
            self.assertTrue(path.name.endswith("_synthetic_bilstm_weighted_seed42"))

    def test_custom_path_is_never_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "custom"
            self.assertEqual(create_run_directory(path, "weighted", 42, synthetic=True), path)
            with self.assertRaises(FileExistsError):
                create_run_directory(path, "weighted", 42)
