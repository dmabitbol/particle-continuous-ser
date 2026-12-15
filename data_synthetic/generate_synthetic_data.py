"""Generate a small, reproducible substitute for aligned SER training data."""

import argparse
import csv
from pathlib import Path

import numpy as np


FRAME_RATE_HZ = 10
FEATURE_DIM = 1024
TARGETS = ("valence", "arousal", "dominance")
CONVERSATIONS_PER_SPLIT = {"train": 3, "dev": 1, "test1": 1, "test2": 1}


def speaker_turns(frame_count: int, speaker_count: int, rng: np.random.Generator):
    activity = np.zeros((frame_count, speaker_count), dtype=bool)
    turns = []
    start = int(rng.integers(2, 8))
    speaker = int(rng.integers(speaker_count))
    while start < frame_count:
        end = min(start + int(rng.integers(15, 75)), frame_count)
        activity[start:end, speaker] = True
        turns.append((speaker, start, end))
        # A negative gap represents two speakers talking at once.
        gap = int(rng.choice((-6, -3, 0, 0, 2, 4, 8)))
        start = end + gap
        speaker = (speaker + int(rng.integers(1, speaker_count))) % speaker_count
        if end == frame_count:
            break
    return activity, turns


def generate(root: Path, seed: int) -> None:
    rng = np.random.default_rng(seed)
    annotation_dir = root / "data" / "processed"
    embedding_dir = root / "data" / "cache"
    annotation_dir.mkdir(parents=True, exist_ok=True)
    embedding_dir.mkdir(parents=True, exist_ok=True)

    mixing = rng.normal(size=(6, FEATURE_DIM)) / np.sqrt(6)
    manifest_rows = []
    diarization_rows = []
    conversation_number = 0

    for split, count in CONVERSATIONS_PER_SPLIT.items():
        for _ in range(count):
            conversation_number += 1
            conversation_id = f"synthetic_{conversation_number:02d}"
            speaker_count = 2 if conversation_number % 2 else 3
            speaker_offsets = rng.normal(scale=0.45, size=(speaker_count, FEATURE_DIM))
            for part_number in (1, 2):
                part_id = f"{conversation_id}_part{part_number}"
                duration_s = int(rng.integers(180, 241))
                frame_count = duration_s * FRAME_RATE_HZ
                timestamps = np.arange(frame_count) / FRAME_RATE_HZ

                activity, turns = speaker_turns(frame_count, speaker_count, rng)
                for speaker, start, end in turns:
                    diarization_rows.append((
                        part_id,
                        f"{conversation_id}_speaker{speaker + 1}",
                        f"{start / FRAME_RATE_HZ:.1f}",
                        f"{end / FRAME_RATE_HZ:.1f}",
                    ))

                # Each speaker has an evolving affect state and a fixed feature offset.
                state = np.empty((frame_count, speaker_count, 6))
                state[0] = rng.normal(size=state.shape[1:])
                innovations = rng.normal(scale=0.2, size=state.shape)
                for frame in range(1, frame_count):
                    state[frame] = 0.98 * state[frame - 1] + innovations[frame]

                active_count = activity.sum(axis=1, keepdims=True)
                contributions = activity[..., None] / np.maximum(active_count[..., None], 1)
                speaker_features = state @ mixing + speaker_offsets
                features = (contributions * speaker_features).sum(axis=1)
                features += rng.normal(scale=0.25, size=features.shape)

                # The targets track the audible mixture and carry context through pauses.
                audible_state = (contributions * state).sum(axis=1)
                perceived = np.empty_like(audible_state)
                perceived[0] = audible_state[0]
                for frame in range(1, frame_count):
                    perceived[frame] = 0.85 * perceived[frame - 1] + 0.15 * audible_state[frame]
                targets = 45 * np.tanh(0.7 * perceived[:, :3] + 0.3 * perceived[:, 3:])
                targets += rng.normal(scale=1.5, size=targets.shape)
                observed = rng.random(size=targets.shape) >= 0.01

                annotation_path = annotation_dir / f"{part_id}.csv"
                embedding_path = embedding_dir / f"{part_id}.npz"
                with annotation_path.open("w", newline="", encoding="utf-8") as file:
                    writer = csv.writer(file)
                    writer.writerow(("part_id", "time_s", *TARGETS))
                    for time_s, values, mask in zip(timestamps, targets, observed, strict=True):
                        ratings = [f"{value:.5f}" if valid else "" for value, valid in zip(values, mask, strict=True)]
                        writer.writerow((part_id, f"{time_s:.1f}", *ratings))

                np.savez_compressed(embedding_path, features=features.astype(np.float32), timestamps=timestamps)
                manifest_rows.append(
                    {
                        "conversation_id": conversation_id,
                        "part_id": part_id,
                        "split": split,
                        "duration_s": duration_s,
                        "annotations_path": annotation_path.relative_to(root).as_posix(),
                        "embeddings_path": embedding_path.relative_to(root).as_posix(),
                    }
                )

    with (annotation_dir / "manifest.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(manifest_rows[0]))
        writer.writeheader()
        writer.writerows(manifest_rows)

    with (annotation_dir / "diarization.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("part_id", "speaker_id", "start_s", "end_s"))
        writer.writerows(diarization_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    generate(args.root, args.seed)
