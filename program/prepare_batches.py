import argparse
import csv
from collections.abc import Iterator, Mapping, Sequence
from math import isfinite
from pathlib import Path

import numpy as np
import soundfile as sf

from load_audio import SAMPLE_RATE, load_audio
from load_dataset import DATASET_DIR, load_samples, load_types


DEFAULT_DURATION_SECONDS = 2.0
ONSET_PEAK_FRACTION = 0.01


def trim_leading_silence(waveform: np.ndarray) -> np.ndarray:
    amplitude = np.abs(waveform)
    peak = amplitude.max(initial=0.0)
    if peak == 0:
        return waveform

    onset = np.argmax(amplitude >= peak * ONSET_PEAK_FRACTION)
    return waveform[onset:]


def load_clip(path: Path, clip_length: int) -> np.ndarray:
    waveform = trim_leading_silence(load_audio(path))[:clip_length]
    return np.pad(waveform, (0, clip_length - waveform.size))


def iter_batches(
    samples: Sequence[tuple[Path, str]],
    class_ids: Mapping[str, int],
    *,
    batch_size: int = 32,
    duration_seconds: float = DEFAULT_DURATION_SECONDS,
    shuffle: bool = True,
    seed: int | None = None,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    if batch_size <= 0:
        raise ValueError("Batch size must be greater than zero")

    requested_samples = duration_seconds * SAMPLE_RATE
    clip_length = round(requested_samples) if isfinite(requested_samples) else 0
    if clip_length < 1:
        raise ValueError("Duration must cover at least one audio sample")

    order = np.arange(len(samples))
    if shuffle:
        np.random.default_rng(seed).shuffle(order)

    for start in range(0, len(samples), batch_size):
        indices = order[start : start + batch_size]
        audio = np.empty((len(indices), clip_length), dtype=np.float32)
        targets = np.empty(len(indices), dtype=np.int64)

        for row, index in enumerate(indices):
            path, label = samples[index]
            audio[row] = load_clip(path, clip_length)
            targets[row] = class_ids[label]

        yield audio, targets


def main() -> int:
    parser = argparse.ArgumentParser(description="Show the first batch of waveforms and labels")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seconds", type=float, default=DEFAULT_DURATION_SECONDS)
    args = parser.parse_args()

    try:
        drum_types = load_types(DATASET_DIR / "samples_types.csv")
        samples, missing = load_samples(DATASET_DIR, drum_types)
        if missing:
            raise ValueError(f"The dataset is missing {len(missing)} files. First missing sample: {missing[0]}")
        class_ids = {label: index for index, label in enumerate(drum_types.values())}
        first_batch = next(
            iter_batches(
                samples,
                class_ids,
                batch_size=args.batch_size,
                duration_seconds=args.seconds,
                seed=42,
            ),
            None,
        )
        if first_batch is None:
            raise ValueError("The dataset contains no labeled samples")
    except (OSError, ValueError, KeyError, csv.Error, sf.SoundFileError) as error:
        parser.exit(1, f"Could not prepare the batch: {error}\n")

    audio, targets = first_batch
    print(f"Audio: shape {audio.shape}, dtype {audio.dtype}")
    print(f"Labels: shape {targets.shape}, dtype {targets.dtype}")
    print(f"Classes: {class_ids}")
    print(f"First batch labels: {targets.tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
