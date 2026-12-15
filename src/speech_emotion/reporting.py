"""Write experiment history and render figures without opening GUI windows."""

import csv
import json

import yaml
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from .data import TARGETS


def initialize_run(output, settings):
    for folder in ("checkpoints", "metrics", "figures", "logs"):
        (output / folder).mkdir()
    (output / "config.yaml").write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")


def _metric_row(record):
    row = {k: v for k, v in record.items() if k not in ("train", "dev")}
    for split in ("train", "dev"):
        for mode, scores in record[split].items():
            for name, value in scores.items():
                row[f"{split}_{mode}_{name}"] = value
    return row


def save_best_metrics(output, record):
    """Keep all columns from the single epoch selected for best.pt."""
    row = _metric_row(record)
    path = output / "metrics/best.csv"
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    temporary.replace(path)


def log_epoch(output, record):
    line = json.dumps(record, allow_nan=False)
    print(line, flush=True)
    with (output / "logs/training.log").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    row = _metric_row(record)
    with (output / "metrics/history.csv").open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        if record["epoch"] == 1:
            writer.writeheader()
        writer.writerow(row)


def _save_figure(fig, path):
    # Keep the previous PNG readable until the new one is fully written.
    temporary = path.with_suffix(".tmp")
    fig.savefig(temporary, format="png", dpi=140)
    temporary.replace(path)


def render_curves(output, history, *, include_ccc=True):
    epochs = [r["epoch"] for r in history]

    def plot(ax, train, dev, title):
        ax.plot(epochs, train, "o-", color="#166a87", markersize=3, label="Train (batch average)")
        ax.plot(epochs, dev, "o-", color="#c15023", markersize=3, label="Dev (reconstructed)")
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.grid(alpha=0.2)

    fig = Figure(figsize=(8, 4), layout="constrained")
    ax = fig.subplots()
    plot(ax, [r["train_loss"] for r in history], [r["dev_loss"] for r in history],
         f"Loss (1 − mean {history[0]['mode']} CCC)")
    ax.legend()
    _save_figure(fig, output / "figures/loss_curves.png")
    if not include_ccc:
        return

    for mode in ("weighted", "global"):
        fig = Figure(figsize=(10, 7), layout="constrained")
        axes = fig.subplots(2, 2)
        for ax, name in zip(axes.flat, (*TARGETS, "mean")):
            plot(ax, [r["train"][mode][name] for r in history],
                 [r["dev"][mode][name] for r in history], name.capitalize())
        axes[0, 0].legend(fontsize=8)
        fig.suptitle(f"{mode.capitalize()} CCC")
        _save_figure(fig, output / f"figures/{mode}_ccc.png")
