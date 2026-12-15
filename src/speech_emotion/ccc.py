"""Masked CCC for training windows and reconstructed conversation parts."""

import torch
from torch.nn.utils.rnn import pad_sequence

from .data import TARGETS, stitch_predictions


def ccc(pred, target, mask, mode="weighted"):
    """Return one score per attribute for [sequence, time, attribute] inputs."""
    if pred.ndim != 3 or pred.shape != target.shape or mask.shape != pred.shape:
        raise ValueError("Expected matching [sequence, time, attribute] shapes")
    if mode == "global":
        pred, target, mask = (x.flatten(0, 1).unsqueeze(0) for x in (pred, target, mask))
    elif mode != "weighted":
        raise ValueError("CCC mode must be weighted or global")

    n = mask.sum(1)
    if (n.sum(0) == 0).any():
        raise ValueError("CCC requires observed labels for each attribute")
    # Center only observed pairs. Zero weight removes empty window/attribute pairs.
    def center(x):
        x = x.masked_fill(~mask, 0)
        mean = x.sum(1) / n.clamp_min(1).to(x.dtype)
        return (x - mean[:, None]).masked_fill(~mask, 0), mean

    p, pm = center(pred)
    y, ym = center(target)
    # Multiply population moments by n to cancel the common denominator.
    denominator = p.square().sum(1) + y.square().sum(1) + n * (pm - ym).square()
    # Convention: identical constant traces agree perfectly, others score zero.
    identical = (p == y).all(1) & (pm == ym)
    safe = denominator.masked_fill(denominator == 0, 1)
    scores = torch.where(identical, 1.0, 2 * (p * y).sum(1) / safe)
    return (scores * n).sum(0) / n.sum(0)


def ccc_loss(pred, target, mask, mode="weighted"):
    return 1 - ccc(pred, target, mask, mode).mean()


def evaluate(batches):
    """Score (batch, predictions) pairs after reconstructing the entire split."""
    def joined():
        for batch, pred in batches:
            yield batch, torch.cat((pred.detach().cpu(), batch["targets"].cpu(),
                                    batch["label_mask"].cpu()), dim=-1)

    traces = stitch_predictions(joined())
    if not traces:
        raise ValueError("Empty evaluation split")
    # Only nine channels per frame. Padding here never enters the statistics.
    pred, target, mask = pad_sequence(list(traces.values()), batch_first=True).double().chunk(3, -1)
    report = {}
    for mode in ("weighted", "global"):
        scores = ccc(pred, target, mask.bool(), mode)
        if not scores.isfinite().all():
            raise ValueError("Non-finite evaluation CCC")
        report[mode] = dict(zip(TARGETS, scores.tolist(), strict=True), mean=scores.mean().item())
    return report
