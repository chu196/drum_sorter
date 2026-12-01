import csv
from collections import Counter, defaultdict
from collections.abc import Sequence
from hashlib import file_digest
from pathlib import Path
from random import Random

from load_dataset import DATASET_DIR, load_samples, load_types


SPLIT_PERCENTAGES = {"train": 80, "validation": 20}
DEFAULT_SEED = 42
Sample = tuple[Path, str]


def class_targets(total: int) -> dict[str, int]:
    targets = {name: total * percent // 100 for name, percent in SPLIT_PERCENTAGES.items()}
    by_remainder = sorted(
        SPLIT_PERCENTAGES,
        key=lambda name: total * SPLIT_PERCENTAGES[name] % 100,
        reverse=True,
    )
    for name in by_remainder[: total - sum(targets.values())]:
        targets[name] += 1
    return targets


def split_samples(
    samples: Sequence[Sample], *, seed: int = DEFAULT_SEED
) -> dict[str, list[Sample]]:
    by_digest: dict[bytes, list[Sample]] = defaultdict(list)
    for path, label in sorted(samples):
        with path.open("rb") as file:
            digest = file_digest(file, "sha256").digest()
        by_digest[digest].append((path, label))

    class_counts = Counter(label for _, label in samples)
    remaining = {label: class_targets(count) for label, count in class_counts.items()}
    splits: dict[str, list[Sample]] = {name: [] for name in SPLIT_PERCENTAGES}

    rng = Random(seed)
    groups = list(by_digest.values())
    rng.shuffle(groups)

    groups.sort(key=len, reverse=True)
    for group in groups:
        counts = Counter(label for _, label in group)
        name = max(
            splits,
            key=lambda name: sum(remaining[label][name] * count for label, count in counts.items()),
        )
        splits[name].extend(group)
        for label, count in counts.items():
            remaining[label][name] -= count

    for part in splits.values():
        rng.shuffle(part)
    return splits


def main() -> int:
    try:
        drum_types = load_types(DATASET_DIR / "samples_types.csv")
        samples, missing = load_samples(DATASET_DIR, drum_types)
        if missing:
            raise ValueError(f"The dataset is missing {len(missing)} files. First missing sample: {missing[0]}")
        if not samples:
            raise ValueError("The dataset contains no labeled samples")
        splits = split_samples(samples)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        print(f"Could not split the dataset: {error}")
        return 1

    counts = {name: Counter(label for _, label in part) for name, part in splits.items()}
    print(f"{'Class':<12}" + "".join(f"{name:>12}" for name in splits))
    for label in drum_types.values():
        print(f"{label:<12}" + "".join(f"{part[label]:>12}" for part in counts.values()))
    print(f"{'Total':<12}" + "".join(f"{len(part):>12}" for part in splits.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
