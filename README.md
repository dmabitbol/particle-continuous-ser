# continuous-SER

A research project on continuous speech emotion recognition (SER) from conversational audio. The first milestone is a deterministic BiLSTM baseline that predicts valence, arousal, and dominance. Later experiments will test whether a particle-based temporal model can propagate uncertainty through the sequence.

## Project status

The synthetic generator, PyTorch loaders, BiLSTM training and CCC evaluation are available. Real audio extraction and access to MSP-Conversation are pending.

## Directory layout

```text
continuous-SER/
├── README.md
├── requirements.txt
├── configs/                  # Experiment settings
├── data/                     # Real corpus, processed labels, and feature cache
│   ├── raw/
│   ├── processed/
│   └── cache/
├── data_synthetic/           # Synthetic generator and data
│   ├── generate_synthetic_data.py
│   └── data/
├── src/speech_emotion/        # Python package
│   ├── data/
│   ├── models/
│   │   ├── baselines/         # Reproductions of published models
│   │   │   └── bilstm.py
│   │   └── methods/           # Original models and experimental variants
│   ├── ccc.py
│   └── train.py
└── runs/                     # Run configs, checkpoints, and metrics
```

## Generate or restore the synthetic data

From the repository root, with NumPy installed:

```powershell
python -m pip install numpy
python data_synthetic/generate_synthetic_data.py --root data_synthetic --seed 42
```

The generated manifest is at `data_synthetic/data/processed/manifest.csv`. Read paths in the manifest relative to `data_synthetic/`.

The generator creates 12 parts from six conversations. Each conversation has two or three simulated speakers with turns, pauses, and overlaps. Each part contains:

- An annotation CSV with `part_id`, `time_s`, `valence`, `arousal`, and `dominance` at 10 Hz. Blank ratings should be masked in the loss and metrics.
- An NPZ archive with `features` of shape `[T, 1024]` and `timestamps` of shape `[T]`. The vectors are simulated directly and require no audio or model download.
- Entries in `diarization.csv` with `part_id`, `speaker_id`, `start_s`, and `end_s`. Intervals can overlap. The emotion targets describe the conversation part.

The manifest keeps parts from the same conversation in the same split.

## Load a batch

Run these commands from the repository root in PowerShell with Python 3.10 or newer.

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
```

In the same environment, try this Python example.

```python
from speech_emotion.data import DataConfig, EmotionDataset, Standardizer, make_loader, stitch_predictions

config = DataConfig()
stats = Standardizer.fit(EmotionDataset("data_synthetic", "train", config))
train = EmotionDataset("data_synthetic", "train", config, transform=stats)
loader = make_loader(train, seed=42)
batch = next(iter(loader))
print(batch["features"].shape, batch["targets"].shape)
print(batch["lengths"])

# Check reconstruction using timestamps as stand-ins for model outputs.
dev = EmotionDataset("data_synthetic", "dev", config, transform=stats)
traces = stitch_predictions((b, b["timestamps"]) for b in make_loader(dev))
print({part: len(trace) for part, trace in traces.items()})
```

For evaluation, replace `b["timestamps"]` with predictions of shape
`[B, T, 3]`. Reconstruction returns one CPU tensor per part, even if windows
arrive out of order. It raises on duplicate frames or gaps within a received
part. Use the complete evaluation loader so no entire parts are skipped.

### Baseline and configurable choices

The [MSP-Conversation baseline, Section VII](https://arxiv.org/html/2603.22536v1#S7)
uses sections up to 60 seconds with 5 seconds of overlap, batches of 64
sections and midpoint reconstruction. At 10 Hz this gives 600 frames per
window and a stride of 550. Window boundaries never cross parts.

The following are project choices where the paper leaves implementation details open.

| Setting | Default and alternatives |
|---|---|
| `DataConfig(window_frames=600, overlap_frames=50)` | Use `None` for full parts. Sizes are in frames, including when changing `frame_rate`. |
| `tail="keep"` | Keep a short final section. `"shift"` moves it back to fit where possible. `"drop"` discards incomplete sections and can prevent complete reconstruction. |
| `train_overlap="midpoint"` | Use `loss_mask` to supervise each frame once, as in evaluation. Set `"all"` to supervise both copies. |
| `labels="auto"` | Require labels except for Test2, where available labels are read. Use `"required"`, `"optional"` or `"ignore"` to override. |
| `lag_frames=0` | Synthetic or already aligned traces. Set to 30 for uncorrected 10 Hz consensus traces only. The last rating is repeated at the end of the part. |
| `feature_dim=1024`, `timestamp_tolerance=1e-4` | Validate feature width and alignment in seconds. |
| `transform=stats` | Standardize each embedding channel and each VAD attribute using training statistics only. Reuse the same stats for both test splits and save them with model weights. Use `stats.inverse_targets(predictions)` to restore original units. Omitting the transform returns raw values. |
| `make_loader(..., batch_size=64, shuffle=None, seed=None)` | Shuffle only training windows by default. Supply a seed for repeatable ordering. |
| `pad_to=None, padding_side="right", padding_value=0.0` | Pad features to the longest sequence in each batch. Set `pad_to=600` for fixed width. Use right padding for packed BiLSTM inputs. |
| Other loader options | PyTorch defaults include `num_workers=0` and `drop_last=False`. Pass overrides directly to `make_loader`. On Windows guard worker startup with `if __name__ == "__main__":`. |

### Batch fields

- `features` has shape `[B, T, D]`. `targets` has shape `[B, T, 3]` in valence, arousal, dominance order. Both use float32.
- `valid_mask` selects real frames, including silence. `lengths` holds unpadded lengths. `timestamps` gives seconds from the start of the part.
- `label_mask` selects observed values per attribute. Missing targets are filled with zero. `loss_mask` also applies the overlap policy. Select valid pairs before calculating CCC statistics.
- `keep_mask` selects frames for reconstruction. All masks are boolean and false on padding.
- `conversation_id`, `part_id`, `window_index`, `start_frame`, `end_frame` (exclusive) and `part_length` locate each window.

## Label normalization

The training script fits one mean and population standard deviation per
attribute over observed training frames, counting each overlapping frame once.
It applies these same constants to every split. A standalone dataset without
a transform returns raw labels. Avoid estimating statistics per part or window,
which would remove differences in emotional level and require inference labels.
CCC is unchanged when both predictions and references undergo the same affine
rescaling per attribute. Use `stats.inverse_targets` for plots or errors in
original units, and exclude missing labels with the mask.

## First training milestone

The BiLSTM processes each window independently with zero initial hidden and
cell states. Keep short windows and use right padding. Packing excludes padding
from both recurrent directions. Both windows see the full overlap as context.
Use `loss_mask` for supervision and `valid_mask` for the model.

```python
from speech_emotion.models.baselines import BiLSTM

model = BiLSTM()
predictions = model(batch["features"], batch["lengths"], batch["valid_mask"])
```

## Train and compare CCC objectives

The CLI reads `configs/baselines/bilstm_synthetic.yaml` automatically. Edit this file
to change the default experiment. Explicit flags override the selected YAML
for one run only. Use `--config` to select another file instead. Missing
settings in a partial YAML use Python defaults. Relative data paths resolve
from the working directory.

```powershell
$env:PYTHONPATH = "src"
python -m speech_emotion.train --epochs 10 --lr 0.001 --hidden-size 128
python -m speech_emotion.train --config runs/synthetic_report_smoke_test/config.yaml --root data_synthetic
python -m speech_emotion.train --help
```

Every run saves the resolved settings in its own `config.yaml`. Replaying
that file trains from scratch in a new directory. It does not resume model
weights. Override `--root` and `--device` when moving to another machine.
Use the same dataset and code revision for reproducibility.

Each run gets a new directory, for example
`runs/2026-12-15_14-30-00_synthetic_bilstm_weighted_seed42/`. The automatic
name includes `synthetic` when the resolved dataset root directory is named
`data_synthetic`. Custom output paths are unchanged. The timestamp uses local
time. Identical names receive suffixes `_02`, `_03`, etc. The script prints
the full path before the first epoch. Use `--output runs/weighted` for a
custom directory that does not already exist. Both commands default to 50 epochs,
batch size 64, seed 42 and CPU. Override with `--epochs`, `--batch-size`,
`--seed` or `--device`.

```powershell
$env:PYTHONPATH = "src"
python -m speech_emotion.train
python -m speech_emotion.train --mode global
```

| Mode | Training loss uses | Development checkpoint uses |
|---|---|---|
| `weighted` (C, default) | CCC per window weighted by valid frame count | CCC per reconstructed part weighted by valid frame count |
| `global` (B) | One CCC across each mini-batch | One CCC across the complete reconstructed split |

Compute each attribute separately, then average the three scores. Loss is
one minus that mean. A strict improvement in the selected development mean
saves the best checkpoint. Ties keep the earlier epoch. Test data never
enters training or selection.

```text
<run>/
├── config.yaml
├── checkpoints/
│   ├── best.pt
│   └── last.pt
├── metrics/
│   ├── best.csv
│   ├── history.csv
│   └── summary.json
├── figures/
│   ├── loss_curves.png
│   ├── weighted_ccc.png
│   └── global_ccc.png
└── logs/
    └── training.log
```

`metrics/best.csv` contains the complete history row for the epoch saved in
`checkpoints/best.pt`. It updates only when that checkpoint improves.
Development scores use the selected weights. Training scores are the batch
averages logged during that epoch, without an extra evaluation pass.

Each epoch records the loss and both CCC methods for valence, arousal,
dominance and their mean. Training values average optimizer steps equally,
including the last partial batch, with dropout active and weights changing.
Development uses fixed weights, dropout disabled and reconstructed parts.
The CSV columns include `train_loss`, `train_weighted_valence` and
`dev_global_arousal`. The log contains one JSON record per epoch. The summary
includes the best and latest records and elapsed seconds through checkpoint
writing. Only `loss_curves.png` refreshes every 25 completed epochs.
The final epoch updates the loss plot and generates both CCC plots once.
Both checkpoints contain model
weights and training normalization statistics, without optimizer state.

Counts are attribute-specific. Empty window/attribute pairs have zero weight.
A completely missing attribute in a batch or evaluation split raises an error.
For constant traces we assign one to exact matches and zero otherwise.
Constant targets alone provide no useful CCC gradient. These conventions
and aggregation modes are project choices.

## Evaluate a checkpoint

From the repository root in Bash or WSL, set RUN to your experiment directory.

```bash
RUN=runs/2026-12-15_15-38-38_synthetic_bilstm_weighted_seed42
PYTHONPATH=src python -m speech_emotion.evaluate --checkpoint "$RUN/checkpoints/best.pt" --root data_synthetic --split test1 test2
```

The command reuses training normalization and writes separate reports under
`evaluation/best/` in the run directory. Repeating it replaces the requested
reports. The combined `metrics.csv` in the same folder includes one row per
available test split with loss, weighted and global CCC by attribute and their
means. Evaluating just one split retains the other split's saved scores.
Omit `--root` to use the saved path on the original machine.
Only labeled splits can be scored. The default is Test1 because the official
MSP-Conversation Test2 labels are withheld.

To evaluate a labeled split from Python, reuse the saved normalization.

```python
import torch
from speech_emotion.data import DataConfig, EmotionDataset, Standardizer, make_loader
from speech_emotion.models.baselines import BiLSTM
from speech_emotion.train import score

# Replace this example directory with the path printed during training.
run = torch.load("runs/2026-12-15_14-30-00_synthetic_bilstm_weighted_seed42/checkpoints/best.pt",
                 map_location="cpu", weights_only=True)
model = BiLSTM(**run.get("architecture", {}))
model.load_state_dict(run["model"])
test = EmotionDataset("data_synthetic", "test1", DataConfig(**run["config"]),
                      transform=Standardizer(**run["normalization"]))
print(score(model, make_loader(test), "cpu"))
```

## MSP-Conversation integration

Once the corpus is available, convert its published partitions and processed
traces into the synthetic manifest schema. Use globally unique part IDs and
one row per part. Paths are relative to the dataset root. For example, use
`EmotionDataset(".", "dev")` with `data/processed/manifest.csv` in this repository.
Use `manifest=` to change the manifest path. Leave `annotations_path` blank for
unlabeled Test2. The adapter should align both streams to a zero-based grid
of `round(duration_s * frame_rate)` frames and verify any prior lag correction.

For the baseline, segment audio before WavLM extraction and mean-pool using
120 ms windows every 100 ms. To retain different contextual embeddings in
overlaps, set each row's `embeddings_path` to a template such as
`data/cache/part01_{start}_{end}.npz`. The loader also accepts `{window_index}`.
Each archive then holds only that window, with timestamps relative to the
part. A literal path loads a full part, as in the synthetic data.

Reference: [MSP-Conversation: A Corpus for Naturalistic, Time-Continuous Emotion Recognition](https://arxiv.org/abs/2603.22536).
