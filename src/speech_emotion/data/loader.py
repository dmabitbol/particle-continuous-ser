"""Batch variable-length sequences and restore part-level predictions."""

from functools import partial

import torch
from torch.utils.data import DataLoader, default_collate


def collate_windows(samples, *, pad_to=None, padding_side="right", padding_value=0.0):
    """Pad only time-dependent fields. All masks use True for selected frames."""
    lengths = torch.tensor([s["length"] for s in samples])
    width = int(lengths.max()) if pad_to is None else pad_to
    if width < lengths.max() or padding_side not in {"left", "right"}:
        raise ValueError("Check pad_to and padding_side")
    offsets = width - lengths if padding_side == "left" else torch.zeros_like(lengths)
    positions = torch.arange(width) - offsets[:, None]
    valid = (positions >= 0) & (positions < lengths[:, None])
    batch = {"lengths": lengths, "valid_mask": valid}
    temporal = {"features", "targets", "label_mask", "timestamps", "keep_mask", "loss_mask"}
    for key, example in samples[0].items():
        if key in temporal:
            fill = padding_value if key == "features" else 0
            padded = example.new_full((len(samples), width, *example.shape[1:]), fill)
            for i, sample in enumerate(samples):
                start = int(offsets[i])
                padded[i, start:start + sample["length"]] = sample[key]
            batch[key] = padded
        elif key != "length":
            batch[key] = default_collate([s[key] for s in samples])
    return batch


def make_loader(dataset, *, batch_size=64, shuffle=None, seed=None, pad_to=None,
                padding_side="right", padding_value=0.0, **kwargs):
    """Additional arguments such as num_workers and drop_last go to PyTorch."""
    if shuffle is None:
        shuffle = dataset.split == "train" and "sampler" not in kwargs
    if seed is not None:
        kwargs["generator"] = torch.Generator().manual_seed(seed)
    collate = partial(collate_windows, pad_to=pad_to, padding_side=padding_side,
                      padding_value=padding_value)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      collate_fn=collate, **kwargs)


def stitch_predictions(batches):
    """Consume (batch, predictions) pairs in any order. Return CPU tensors by part."""
    traces, covered = {}, {}
    for batch, predictions in batches:
        if predictions.shape[:2] != batch["valid_mask"].shape:
            raise ValueError("Expected predictions with leading dimensions [batch, time]")
        predictions = predictions.detach().cpu()
        for i, pid in enumerate(batch["part_id"]):
            length = int(batch["part_length"][i])
            if pid not in traces:
                traces[pid] = predictions.new_empty((length, *predictions.shape[2:]))
                covered[pid] = torch.zeros(length, dtype=torch.bool)
            valid = batch["valid_mask"][i].cpu()
            keep = batch["keep_mask"][i].cpu()[valid]
            frames = int(batch["start_frame"][i]) + torch.where(keep)[0]
            if covered[pid][frames].any():
                raise ValueError(f"{pid}: duplicate predictions")
            traces[pid][frames] = predictions[i, valid][keep]
            covered[pid][frames] = True
    for pid, seen in covered.items():
        if not seen.all():
            raise ValueError(f"{pid}: incomplete prediction trace")
    return traces
