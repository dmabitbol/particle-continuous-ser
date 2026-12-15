"""Train the baseline and select a checkpoint using development data only."""

import json
import sys
from dataclasses import asdict
from datetime import datetime
from itertools import count
from pathlib import Path
from time import perf_counter

import torch

from .ccc import ccc, evaluate
from .config import parse_training_args
from .data import DataConfig, EmotionDataset, Standardizer, TARGETS, make_loader
from .models.baselines import BiLSTM
from .reporting import initialize_run, log_epoch, render_curves, save_best_metrics


def predict(model, batch, device):
    return model(batch["features"].to(device), batch["lengths"], batch["valid_mask"])


@torch.no_grad()
def score(model, loader, device):
    model.eval()
    return evaluate((batch, predict(model, batch, device)) for batch in loader)


def create_run_directory(output, mode, seed, *, synthetic=False):
    """Reserve a unique directory without overwriting an earlier experiment."""
    if output is not None:
        path = Path(output)
        path.mkdir(parents=True, exist_ok=False)
        return path

    dataset_tag = "_synthetic" if synthetic else ""
    name = f"{datetime.now():%Y-%m-%d_%H-%M-%S}{dataset_tag}_bilstm_{mode}_seed{seed}"
    runs = Path("runs")
    runs.mkdir(exist_ok=True)
    for number in count(1):
        path = runs / (name if number == 1 else f"{name}_{number:02d}")
        try:
            # Atomic creation also covers concurrent launches in the same second.
            path.mkdir()
            return path
        except FileExistsError:
            continue


def figures_due(epoch, epochs):
    return epoch % 25 == 0 or epoch == epochs


def train(root, output=None, mode="weighted", epochs=50, batch_size=64, seed=42, device="cpu",
          config=DataConfig(), lr=1e-4, projection_dim=512, hidden_size=256,
          dropout=0.5, num_layers=2):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    started = perf_counter()
    torch.manual_seed(seed)
    train_set = EmotionDataset(root, "train", config)
    stats = Standardizer.fit(train_set)
    train_set.transform = stats
    train_loader = make_loader(train_set, batch_size=batch_size, seed=seed)
    dev = EmotionDataset(root, "dev", config, transform=stats)
    dev_loader = make_loader(dev, batch_size=batch_size)
    architecture = dict(feature_dim=config.feature_dim, projection_dim=projection_dim,
                        hidden_size=hidden_size, dropout=dropout, num_layers=num_layers,
                        output_dim=len(TARGETS))
    model = BiLSTM(**architecture).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    synthetic = Path(root).resolve().name.casefold() == "data_synthetic"
    output = create_run_directory(output, mode, seed, synthetic=synthetic)
    print(f"Saving experiment to {output.resolve()}", file=sys.stderr, flush=True)
    initialize_run(output, dict(root=str(Path(root).resolve()), data=asdict(config),
                               model={"name": "BiLSTM", **architecture}, mode=mode,
                               optimizer=dict(name="Adam", lr=lr), epochs=epochs,
                               batch_size=batch_size, seed=seed, device=str(device),
                               normalization="train_zscore", torch_version=str(torch.__version__)))
    best = -float("inf")
    history = []
    other = "global" if mode == "weighted" else "weighted"
    for epoch in range(1, epochs + 1):
        epoch_start = perf_counter()
        model.train()
        totals = {key: torch.zeros(len(TARGETS), device=device) for key in (mode, other)}
        losses = []
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            pred = predict(model, batch, device)
            target, mask = batch["targets"].to(device), batch["loss_mask"].to(device)
            scores = ccc(pred, target, mask, mode)
            loss = 1 - scores.mean()
            if not loss.isfinite():
                raise ValueError("Non-finite training loss")
            # Use the same dropout realization for both metrics, with no second forward pass.
            totals[mode] += scores.detach()
            totals[other] += ccc(pred.detach(), target, mask, other)
            losses.append(loss.item())
            loss.backward()
            optimizer.step()

        if not losses:
            raise ValueError("Training loader produced no batches")
        training = {}
        for key, total in totals.items():
            values = total / len(losses)
            training[key] = dict(zip(TARGETS, values.tolist()), mean=values.mean().item())
        report = score(model, dev_loader, device)
        # A single mode controls both optimization and checkpoint selection.
        current = report[mode]["mean"]
        record = dict(epoch=epoch, mode=mode, improved=current > best,
                      train_loss=sum(losses) / len(losses), dev_loss=1 - current,
                      epoch_seconds=perf_counter() - epoch_start, train=training, dev=report)
        history.append(record)
        log_epoch(output, record)
        checkpoint = dict(model=model.state_dict(), architecture=architecture, normalization=asdict(stats),
                          config=asdict(config), seed=seed, batch_size=batch_size, **record)
        torch.save(checkpoint, output / "checkpoints/last.pt")
        if current > best:
            best = current
            best_record = record
            torch.save(checkpoint, output / "checkpoints/best.pt")
            save_best_metrics(output, record)
        summary = dict(mode=mode, duration_seconds=perf_counter() - started,
                       best=best_record, last=record)
        (output / "metrics/summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if figures_due(epoch, epochs):
            render_curves(output, history, include_ccc=(epoch == epochs))
    return output / "checkpoints/best.pt"


if __name__ == "__main__":
    train(**parse_training_args())
