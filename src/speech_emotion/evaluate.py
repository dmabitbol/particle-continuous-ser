"""Score a saved BiLSTM checkpoint on labeled test splits."""

import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import torch
import yaml

from .data import DataConfig, EmotionDataset, Standardizer, make_loader
from .models.baselines import BiLSTM
from .train import score


def write_metrics_csv(directory):
    """Rebuild from both saved reports, even when only one split was requested."""
    rows = []
    for split in ("test1", "test2"):
        path = directory / f"{split}.json"
        if not path.exists():
            continue
        report = json.loads(path.read_text(encoding="utf-8"))
        row = {key: report[key] for key in ("split", "checkpoint", "epoch", "selection_mode", "loss")}
        for mode in ("weighted", "global"):
            for name, value in report[mode].items():
                row[f"{mode}_ccc_{name}"] = value
        row["root"] = report["root"]
        rows.append(row)
    if rows:
        with (directory / "metrics.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def evaluate_checkpoint(checkpoint, splits, root=None, device="cpu"):
    checkpoint = Path(checkpoint)
    run = checkpoint.parent.parent
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if root is None:
        root = yaml.safe_load((run / "config.yaml").read_text(encoding="utf-8"))["root"]
    # Never fit statistics on a test split. Require labels for every scored part.
    stats = Standardizer(**state["normalization"])
    config = replace(DataConfig(**state["config"]), labels="required")
    if config.tail == "drop":
        raise ValueError("Full-part evaluation requires complete temporal coverage")
    model = BiLSTM(**state.get("architecture", {}))
    model.load_state_dict(state["model"])
    model.to(device)

    for split in splits:
        dataset = EmotionDataset(root, split, config, transform=stats)
        loader = make_loader(dataset, batch_size=state["batch_size"], shuffle=False)
        metrics = score(model, loader, device)
        report = dict(checkpoint=checkpoint.name, epoch=state["epoch"], split=split,
                      root=str(Path(root).resolve()), selection_mode=state["mode"],
                      loss=1 - metrics[state["mode"]]["mean"], **metrics)
        directory = run / "evaluation" / checkpoint.stem
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{split}.json"
        result = json.dumps(report, indent=2, allow_nan=False)
        path.write_text(result + "\n", encoding="utf-8")
        write_metrics_csv(directory)
        print(path, result, sep="\n", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", dest="splits", nargs="+", choices=["test1", "test2"],
                        default=["test1"])
    parser.add_argument("--root", help="Override the dataset path saved in config.yaml")
    parser.add_argument("--device", default="cpu")
    evaluate_checkpoint(**vars(parser.parse_args()))
