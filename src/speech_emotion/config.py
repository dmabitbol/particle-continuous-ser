"""Resolve the selected YAML and explicit CLI overrides before training."""

import argparse
import math
from dataclasses import fields
from pathlib import Path

import yaml

from .data import DataConfig, TARGETS


REFERENCE = Path(__file__).resolve().parents[2] / "configs/baselines/bilstm_synthetic.yaml"


def _check_keys(section, values, allowed):
    if not isinstance(values, dict):
        raise ValueError(f"{section} must be a YAML mapping")
    unknown = set(values) - set(allowed)
    if unknown:
        raise ValueError(f"Unknown {section} options: {unknown}")


def load_config(path):
    """Read a reference file or a previous run, never its original output path."""
    settings = yaml.safe_load(Path(path).read_text(encoding="utf-8-sig"))
    _check_keys("training", settings, {
        "root", "device", "epochs", "batch_size", "seed", "mode", "optimizer",
        "model", "data", "normalization", "torch_version",
    })
    data = settings.pop("data", {})
    model = settings.pop("model", {})
    optimizer = settings.pop("optimizer", {})
    _check_keys("data", data, [field.name for field in fields(DataConfig)])
    _check_keys("model", model, {"name", "projection_dim", "hidden_size", "num_layers",
                                 "dropout", "feature_dim", "output_dim"})
    _check_keys("optimizer", optimizer, {"name", "lr"})
    if model.pop("name", "BiLSTM") != "BiLSTM" or optimizer.get("name", "Adam") != "Adam":
        raise ValueError("This trainer supports BiLSTM and Adam only")
    if settings.pop("normalization", "train_zscore") != "train_zscore":
        raise ValueError("Only train_zscore normalization is supported")
    # Saved runs include derived dimensions and informational environment metadata.
    settings.pop("torch_version", None)
    config = DataConfig(**data)
    if (model.pop("feature_dim", config.feature_dim) != config.feature_dim or
            model.pop("output_dim", len(TARGETS)) != len(TARGETS)):
        raise ValueError("Model dimensions disagree with the data or VAD targets")
    settings.setdefault("root", "data_synthetic")
    return dict(settings, **model, config=config, lr=optimizer.get("lr", 1e-4))


def parse_training_args(argv=None):
    # Suppress absent flags so argparse cannot replace values from the YAML.
    parser = argparse.ArgumentParser(argument_default=argparse.SUPPRESS, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=REFERENCE,
                        help=f"Reference or saved run YAML (default: configs/baselines/{REFERENCE.name})")
    parser.add_argument("--root")
    parser.add_argument("--output", help="New directory, automatically named if omitted")
    parser.add_argument("--mode", choices=["weighted", "global"])
    parser.add_argument("--device")
    for key in ("epochs", "batch-size", "seed", "hidden-size", "projection-dim", "num-layers"):
        parser.add_argument("--" + key, type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--dropout", type=float)
    overrides = vars(parser.parse_args(argv))
    try:
        settings = load_config(overrides.pop("config"))
        settings.update(overrides)
        if settings.get("mode", "weighted") not in ("weighted", "global"):
            raise ValueError("mode must be weighted or global")
        for key in ("epochs", "batch_size", "hidden_size", "projection_dim", "num_layers", "seed"):
            if key in settings and (type(settings[key]) is not int or
                                    (key != "seed" and settings[key] < 1)):
                raise ValueError(f"Invalid integer for {key}")
        for key in ("lr", "dropout"):
            if key in settings:
                settings[key] = float(settings[key])
                if not math.isfinite(settings[key]):
                    raise ValueError(f"Invalid {key}")
        if settings["lr"] <= 0 or not 0 <= settings.get("dropout", 0.5) <= 1:
            raise ValueError("Expected lr > 0 and dropout in [0, 1]")
        return settings
    except (OSError, yaml.YAMLError, TypeError, ValueError) as error:
        parser.error(str(error))
