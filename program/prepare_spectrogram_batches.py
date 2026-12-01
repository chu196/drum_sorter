import argparse
import csv
from collections.abc import Iterable, Iterator

import numpy as np
import soundfile as sf

from audio_features import log_spectrogram
from load_dataset import DATASET_DIR, load_samples, load_types
from prepare_batches import iter_batches
from split_dataset import DEFAULT_SEED, SPLIT_PERCENTAGES, split_samples


def iter_spectrogram_batches(
    audio_batches: Iterable[tuple[np.ndarray, np.ndarray]],
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    for audio, labels in audio_batches:
        features = np.stack([log_spectrogram(waveform) for waveform in audio])
        yield features[:, None, :, :], labels


def main() -> int:
    parser = argparse.ArgumentParser(description="Show the first batch of spectrograms and labels")
    parser.add_argument("--split", choices=SPLIT_PERCENTAGES, default="train")
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    try:
        drum_types = load_types(DATASET_DIR / "samples_types.csv")
        samples, missing = load_samples(DATASET_DIR, drum_types)
        if missing:
            raise ValueError(f"The dataset is missing {len(missing)} files. First missing sample: {missing[0]}")

        selected = split_samples(samples)[args.split]
        class_ids = {label: index for index, label in enumerate(drum_types.values())}
        audio_batches = iter_batches(
            selected,
            class_ids,
            batch_size=args.batch_size,
            shuffle=args.split == "train",
            seed=DEFAULT_SEED,
        )
        first_batch = next(iter_spectrogram_batches(audio_batches), None)
        if first_batch is None:
            raise ValueError(f"The {args.split} split contains no samples")
    except (OSError, ValueError, KeyError, csv.Error, sf.SoundFileError) as error:
        parser.exit(1, f"Could not prepare the batch: {error}\n")

    features, labels = first_batch
    print(f"{args.split} split: {len(selected)} samples")
    print(f"Spectrograms: shape {features.shape}, dtype {features.dtype}")
    print(f"Labels: shape {labels.shape}, dtype {labels.dtype}")
    print(f"Classes: {class_ids}")
    print(f"First batch labels: {labels.tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
