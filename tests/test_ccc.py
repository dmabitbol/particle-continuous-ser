import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

from speech_emotion.ccc import ccc, ccc_loss, evaluate
from speech_emotion.train import train


class CCCTests(unittest.TestCase):
    def test_constant_predictions_and_between_window_differences(self):
        y = torch.tensor([[10., 20., 30.], [70., 80., 90.]])[..., None]
        p = y.mean(1, keepdim=True).expand_as(y)
        mask = torch.ones_like(y, dtype=torch.bool)
        self.assertAlmostEqual(ccc(p, y, mask).item(), 0)
        self.assertAlmostEqual(ccc(p, y, mask, "global").item(), 27 / 28)

    def test_weights_and_masked_gradients(self):
        y = torch.tensor([[0., 1., 0., 1.], [0., 1., 0., 1.]])[..., None]
        p = y.clone()
        p[1] = 1 - y[1]
        p.requires_grad_()
        mask = torch.ones_like(y, dtype=torch.bool)
        mask[1, 2:] = False
        y[~mask] = float("nan")
        loss = ccc_loss(p, y, mask)
        self.assertAlmostEqual(loss.item(), 1 - 2 / 6)
        loss.backward()
        self.assertTrue(p.grad.isfinite().all())
        self.assertFalse(p.grad[~mask].any())

    def test_constants(self):
        y = torch.ones(1, 3, 1)
        mask = y.bool()
        self.assertEqual(ccc(y, y, mask).item(), 1)
        self.assertEqual(ccc(y * 2, y, mask).item(), 0)
        with self.assertRaises(ValueError):
            ccc(y, y, ~mask)

    def test_evaluate_reconstructs_before_scoring(self):
        def window(start):
            y = torch.arange(start, start + 3).float()[None, :, None].repeat(1, 1, 3)
            keep = torch.tensor([[True, True, False] if start == 0 else [False, True, True]])
            batch = dict(part_id=["p"], start_frame=[start], part_length=[4],
                         valid_mask=torch.ones_like(keep), keep_mask=keep,
                         targets=y, label_mask=torch.ones_like(y, dtype=torch.bool))
            return batch, y.masked_fill(~keep[..., None], 100)

        report = evaluate([window(1), window(0)])
        for mode in ("weighted", "global"):
            self.assertEqual(report[mode]["mean"], 1)

    def test_checkpoint_matches_objective(self):
        # Opposite development rankings ensure the mode actually selects the winner.
        def metrics(value):
            return dict.fromkeys(("valence", "arousal", "dominance", "mean"), value)

        reports = [{"weighted": metrics(.8), "global": metrics(.2)},
                   {"weighted": metrics(.3), "global": metrics(.9)}]
        target = torch.arange(12.).reshape(1, 4, 3)
        batch = dict(features=target, targets=target, loss_mask=torch.ones_like(target).bool())
        with tempfile.TemporaryDirectory() as tmp, patch("speech_emotion.train.EmotionDataset"), \
                patch("speech_emotion.train.Standardizer.fit", return_value=self.stats()), \
                patch("speech_emotion.train.make_loader", return_value=[batch]), \
                patch("speech_emotion.train.predict", side_effect=lambda m, b, d: m(b["features"])), \
                patch("speech_emotion.train.BiLSTM", side_effect=lambda **kw: nn.Linear(3, 3)):
            for mode, epoch in [("weighted", 1), ("global", 2)]:
                with patch("speech_emotion.train.score", side_effect=reports):
                    path = train(".", Path(tmp) / mode, mode, epochs=2)
                    self.assertEqual(torch.load(path, weights_only=True)["epoch"], epoch)
                    run = path.parent.parent
                    self.assertEqual(torch.load(run / "checkpoints/last.pt", weights_only=True)["epoch"], 2)
                    summary = json.loads((run / "metrics/summary.json").read_text())
                    self.assertEqual(summary["best"]["epoch"], epoch)
                    with (run / "metrics/history.csv").open() as stream:
                        rows = list(csv.DictReader(stream))
                    self.assertEqual(len(rows), 2)
                    with (run / "metrics/best.csv").open() as stream:
                        self.assertEqual(list(csv.DictReader(stream)), [rows[epoch - 1]])
                    for row in rows:
                        mean = sum(float(row[f"train_{mode}_{key}"])
                                   for key in ("valence", "arousal", "dominance")) / 3
                        self.assertAlmostEqual(float(row["train_loss"]), 1 - mean, places=6)
                    for name in ("loss_curves", "weighted_ccc", "global_ccc"):
                        self.assertTrue((run / f"figures/{name}.png").stat().st_size > 0)

    @staticmethod
    def stats():
        from speech_emotion.data import Standardizer
        return Standardizer(*(torch.ones(3) for _ in range(4)))
