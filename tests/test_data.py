import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from speech_emotion.data import DataConfig, EmotionDataset, make_loader, stitch_predictions, windows


class LoaderTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.times = np.arange(9) / 10
        self.x = np.arange(18, dtype=np.float32).reshape(9, 2)
        np.savez(self.root / "x.npz", features=self.x, timestamps=self.times)
        with (self.root / "y.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["part_id", "time_s", "valence", "arousal", "dominance"])
            for i, t in enumerate(self.times):
                writer.writerow(["p", t, i, "" if i == 2 else i, i])

    def dataset(self, split="train", path="x.npz", **kwargs):
        (self.root / "manifest.csv").write_text(
            "conversation_id,part_id,split,duration_s,annotations_path,embeddings_path\n"
            f"c,p,{split},0.9,y.csv,{path}\n")
        cfg = DataConfig(feature_dim=2, window_frames=6, overlap_frames=2, **kwargs)
        return EmotionDataset(self.root, split, cfg, manifest="manifest.csv")

    def test_windows(self):
        self.assertEqual(len(windows(1150)), 2)
        self.assertEqual(windows(1150)[0].keep_end, 575)
        self.assertEqual(windows(1840)[-1].start, 1650)
        self.assertEqual(windows(1840, tail="shift")[-1].start, 1240)
        self.assertEqual(len(windows(1840, tail="drop")), 3)
        self.assertEqual(len(windows(1840, None)), 1)
        with self.assertRaises(ValueError):
            windows(100, 10, 10)

    def test_masks_and_stitching(self):
        ds = self.dataset()
        for side in ("left", "right"):
            batch = next(iter(make_loader(ds, shuffle=False, padding_side=side)))
            self.assertEqual(batch["lengths"].tolist(), [6, 5])
            self.assertEqual(batch["valid_mask"].sum(), 11)
            self.assertEqual(batch["keep_mask"].sum(), 9)
            self.assertEqual(batch["loss_mask"].sum(), 26)
            self.assertEqual(batch["label_mask"][0, 2].tolist(), [True, False, True])
            self.assertTrue(batch["targets"].isfinite().all())
            trace = stitch_predictions([(batch, batch["features"])])
            torch.testing.assert_close(trace["p"], torch.from_numpy(self.x))
        ds = self.dataset(train_overlap="all")
        self.assertEqual(next(iter(make_loader(ds)))["loss_mask"].sum(), 32)

    def test_training_statistics(self):
        from speech_emotion.data import Standardizer
        stats = Standardizer.fit(self.dataset())
        torch.testing.assert_close(stats.feature_mean, torch.tensor([8., 9.]))
        torch.testing.assert_close(stats.target_mean, torch.tensor([4., 4.25, 4.]))
        torch.testing.assert_close(stats.feature_std, torch.from_numpy(self.x.std(axis=0)))
        dev = self.dataset("dev")
        with self.assertRaises(ValueError):
            Standardizer.fit(dev)
        raw = dev[0]["targets"]
        dev.transform = stats
        sample = dev[0]
        valid = sample["label_mask"]
        self.assertEqual(sample["targets"][~valid].item(), 0)
        torch.testing.assert_close(stats.inverse_targets(sample["targets"])[valid], raw[valid])

    def test_unlabeled(self):
        (self.root / "y.csv").unlink()
        self.assertFalse(self.dataset("test2")[0]["label_mask"].any())
        with self.assertRaises(FileNotFoundError):
            self.dataset()[0]

    def test_lag_and_window_cache(self):
        for i, section in enumerate([slice(0, 6), slice(4, 9)]):
            np.savez(self.root / f"{i}.npz", features=self.x[section] + i,
                     timestamps=self.times[section])
        ds = self.dataset("dev", "{window_index}.npz", lag_frames=2)
        self.assertEqual(ds[0]["targets"][-1, 0], 7)
        self.assertEqual(ds[1]["targets"][-1, 0], 8)
        batches = list(make_loader(ds, batch_size=1, pad_to=6))
        trace = stitch_predictions((b, b["features"]) for b in reversed(batches))
        self.assertEqual(trace["p"][:, 0].tolist(), [0, 2, 4, 6, 8, 11, 13, 15, 17])
        with self.assertRaises(ValueError):
            stitch_predictions([(batches[0], batches[0]["features"])])

    def test_misalignment(self):
        np.savez(self.root / "x.npz", features=self.x, timestamps=self.times + 0.1)
        with self.assertRaisesRegex(ValueError, "timestamps"):
            self.dataset()[0]

    def test_synthetic_round_trip(self):
        root = Path(__file__).resolve().parents[1] / "data_synthetic"
        total = 0
        for split in ("train", "dev", "test1", "test2"):
            ds = EmotionDataset(root, split)
            loader = make_loader(ds, batch_size=3, seed=42)
            traces = stitch_predictions((b, b["timestamps"]) for b in loader)
            with (root / "data/processed/manifest.csv").open() as stream:
                for row in csv.DictReader(stream):
                    if row["split"] == split:
                        with np.load(root / row["embeddings_path"]) as archive:
                            expected = archive["timestamps"]
                        np.testing.assert_array_equal(traces[row["part_id"]].numpy(), expected)
                        total += len(expected)
        self.assertGreater(total, 0)
