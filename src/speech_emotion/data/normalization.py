"""Fit once on raw training windows and reuse across every split."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class Standardizer:
    feature_mean: torch.Tensor
    feature_std: torch.Tensor
    target_mean: torch.Tensor
    target_std: torch.Tensor

    @classmethod
    def fit(cls, dataset):
        if dataset.split != "train" or dataset.transform is not None:
            raise ValueError("Fit only on an untransformed train dataset")

        # Stream one window at a time. Count shared frames only once, even
        # when experimenting with a loss that supervises both windows.
        width = dataset.config.feature_dim
        count = torch.zeros(width + 3, dtype=torch.float64)
        total = torch.zeros_like(count)
        squares = torch.zeros_like(count)
        for sample in dataset:
            keep = sample["keep_mask"]
            x = sample["features"][keep]
            mask = sample["label_mask"][keep]
            y = sample["targets"][keep].masked_fill(~mask, 0)
            values = torch.cat((x, y), dim=1).double()
            count[:width] += len(x)
            count[width:] += mask.sum(dim=0)
            total += values.sum(dim=0)
            squares += values.square().sum(dim=0)

        if (count == 0).any():
            raise ValueError("Each dimension needs observed training values")
        mean = total / count
        std = (squares / count - mean.square()).clamp_min(0).sqrt()
        std[std < 1e-8] = 1  # Avoid dividing by zero for constant channels.
        return cls(mean[:width].float(), std[:width].float(),
                   mean[width:].float(), std[width:].float())

    def __call__(self, sample):
        sample["features"] = (sample["features"] - self.feature_mean) / self.feature_std
        y = (sample["targets"] - self.target_mean) / self.target_std
        sample["targets"] = y.masked_fill(~sample["label_mask"], 0)
        return sample

    def inverse_targets(self, values):
        """Restore predictions to the original VAD scale for reporting."""
        return values * self.target_std.to(values) + self.target_mean.to(values)
