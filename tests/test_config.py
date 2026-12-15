import tempfile
import unittest
from pathlib import Path

from speech_emotion.config import load_config, parse_training_args


class ConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "config.yaml"

    def test_overrides_do_not_edit_input(self):
        source = ("epochs: 20\nbatch_size: 8\noptimizer: {lr: 0.005}\n"
                  "model: {hidden_size: 32, num_layers: 1}\ndata: {window_frames: 300}\n")
        self.path.write_text(source)
        args = parse_training_args(["--config", str(self.path), "--epochs", "5", "--lr", "1e-3"])
        self.assertEqual(args["epochs"], 5)
        self.assertEqual(args["lr"], .001)
        self.assertEqual(args["batch_size"], 8)
        self.assertEqual(args["hidden_size"], 32)
        self.assertEqual(args["num_layers"], 1)
        self.assertEqual(args["config"].window_frames, 300)
        self.assertEqual(self.path.read_text(), source)

    def test_old_snapshot(self):
        self.path.write_text("model: {name: BiLSTM, feature_dim: 1024, output_dim: 3}\n"
                             "mode: global\ntorch_version: 2.12.0+cpu\nepochs: 2\n")
        args = parse_training_args(["--config", str(self.path)])
        self.assertEqual(args["mode"], "global")
        self.assertEqual(args["epochs"], 2)
        self.assertNotIn("torch_version", args)
        self.assertNotIn("output", args)

    def test_unknown_options_are_rejected(self):
        for text in ("epoch: 5", "model: {dropot: 0.3}", "output: runs/old"):
            self.path.write_text(text)
            with self.assertRaises(ValueError):
                load_config(self.path)
