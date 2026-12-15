"""Read aligned, processed conversation parts without loading the entire corpus."""

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .windows import windows


TARGETS = ("valence", "arousal", "dominance")


@dataclass(frozen=True)
class DataConfig:
    frame_rate: int = 10
    feature_dim: int = 1024
    window_frames: int | None = 600
    overlap_frames: int = 50
    tail: str = "keep"
    labels: str = "auto"  # auto, required, optional, ignore
    lag_frames: int = 0  # use 30 only for uncorrected 10 Hz traces
    train_overlap: str = "midpoint"  # all or midpoint
    timestamp_tolerance: float = 1e-4


def read_labels(path, part_id, times, config):
    values = np.full((len(times), len(TARGETS)), np.nan, dtype=np.float32)
    if path is not None:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            count = 0
            for i, row in enumerate(csv.DictReader(stream)):
                if (i >= len(times) or row["part_id"] != part_id or
                        not np.isclose(float(row["time_s"]), times[i],
                                       atol=config.timestamp_tolerance, rtol=0)):
                    raise ValueError(f"{path}: annotation mismatch at frame {i}")
                values[i] = [float(row[key].strip() or "nan") for key in TARGETS]
                count += 1
            if count != len(times):
                raise ValueError(f"{path}: expected {len(times)} labels, got {count}")

    # Shift once on the complete part. Never repeat the final value of each window.
    if config.lag_frames:
        indices = np.minimum(np.arange(len(times)) + config.lag_frames, len(times) - 1)
        values = values[indices]
    valid = np.isfinite(values)
    values[~valid] = 0  # NaN * 0 would still produce NaN in a masked loss.
    return torch.from_numpy(values), torch.from_numpy(valid)


class EmotionDataset(Dataset):
    """One item per window. Optional transform receives an independent tensor sample."""

    def __init__(self, root, split, config=DataConfig(), *,
                 manifest="data/processed/manifest.csv", transform=None):
        self.root = Path(root)
        self.split = split
        self.config = config
        self.transform = transform
        if config.labels not in {"auto", "required", "optional", "ignore"}:
            raise ValueError("Invalid labels policy")
        if config.train_overlap not in {"all", "midpoint"}:
            raise ValueError("Invalid train_overlap")
        if min(config.frame_rate, config.feature_dim) <= 0 or config.lag_frames < 0:
            raise ValueError("Invalid frame rate, feature dimension or lag")
        self.index = []
        self._cache = None
        seen = set()
        partitions = {}
        with (self.root / manifest).open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream):
                cid, pid = row["conversation_id"], row["part_id"]
                if partitions.setdefault(cid, row["split"]) != row["split"]:
                    raise ValueError(f"Conversation {cid} spans multiple splits")
                if pid in seen:
                    raise ValueError(f"Duplicate part_id: {pid}")
                seen.add(pid)
                if row["split"] != split:
                    continue
                length = round(float(row["duration_s"]) * config.frame_rate)
                spans = windows(length, config.window_frames, config.overlap_frames, config.tail)
                for number, span in enumerate(spans):
                    self.index.append((row, length, number, span))
        if not self.index:
            raise ValueError(f"No windows for split {split!r}")

    def __len__(self):
        return len(self.index)

    def _part(self, row, length):
        # Cache only the most recent part per worker for sequential evaluation.
        pid = row["part_id"]
        if self._cache is not None and self._cache[0] == pid:
            return self._cache[1]
        cfg = self.config
        times = np.arange(length) / cfg.frame_rate
        path = self.root / row["annotations_path"] if row.get("annotations_path") else None
        required = cfg.labels == "required" or (cfg.labels == "auto" and self.split != "test2")
        if cfg.labels == "ignore" or path is None or not path.is_file():
            if required:
                raise FileNotFoundError(f"{pid}: missing annotations at {path}")
            path = None
        targets, mask = read_labels(path, pid, times, cfg)
        # A template allows contextual WavLM features to differ in overlapping windows.
        features = None
        if "{" not in row["embeddings_path"]:
            features = self._features(self.root / row["embeddings_path"], times)
        data = (times, features, targets, mask)
        self._cache = (pid, data)
        return data

    def _features(self, path, times):
        with np.load(path, allow_pickle=False) as archive:
            x = archive["features"].astype(np.float32, copy=False)
            t = archive["timestamps"]
        if x.shape != (len(times), self.config.feature_dim) or not np.isfinite(x).all():
            raise ValueError(f"{path}: invalid features, shape {x.shape}")
        if t.shape != times.shape or not np.allclose(
                t, times, atol=self.config.timestamp_tolerance, rtol=0):
            raise ValueError(f"{path}: timestamps do not match the part grid")
        return torch.from_numpy(x)

    def __getitem__(self, idx):
        row, length, number, span = self.index[idx]
        times, features, targets, mask = self._part(row, length)
        section = slice(span.start, span.end)
        if features is None:
            path = row["embeddings_path"].format(
                window_index=number, start=span.start, end=span.end)
            x = self._features(self.root / path, times[section])
        else:
            x = features[section].clone()
        frames = torch.arange(span.start, span.end)
        keep = (frames >= span.keep_start) & (frames < span.keep_end)
        sample = dict(
            features=x, targets=targets[section].clone(), label_mask=mask[section].clone(),
            timestamps=torch.tensor(times[section]), keep_mask=keep,
            conversation_id=row["conversation_id"], part_id=row["part_id"],
            window_index=number, start_frame=span.start, end_frame=span.end,
            part_length=length, length=len(frames),
        )
        if self.transform:
            sample = self.transform(sample)
        loss_mask = sample["label_mask"].clone()
        if self.split != "train" or self.config.train_overlap == "midpoint":
            loss_mask &= keep[:, None]
        sample["loss_mask"] = loss_mask
        return sample
