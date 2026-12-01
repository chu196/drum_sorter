import csv
from collections import Counter
from pathlib import Path


DATASET_DIR = Path(__file__).resolve().parent.parent / "dataset"
AUDIO_EXTENSIONS = {".wav", ".mp3"}


def load_types(csv_path: Path) -> dict[str, str]:
    with csv_path.open(encoding="utf-8-sig", newline="") as file:
        return {
            row["INDEX"].strip(): row["DRUM TYPE"].strip()
            for row in csv.DictReader(file)
            if row["INDEX"].strip()
        }


def load_samples(
    dataset_dir: Path, drum_types: dict[str, str]
) -> tuple[list[tuple[Path, str]], list[str]]:
    samples_by_id, missing = load_samples_by_id(dataset_dir, drum_types)
    return list(samples_by_id.values()), missing


def load_samples_by_id(
    dataset_dir: Path, drum_types: dict[str, str]
) -> tuple[dict[str, tuple[Path, str]], list[str]]:
    audio_by_name: dict[str, Path] = {}
    for path in (dataset_dir / "samples").iterdir():
        if not path.is_file() or path.suffix.lower() not in AUDIO_EXTENSIONS:
            continue
        key = path.stem.casefold()
        if key in audio_by_name:
            raise ValueError(f"Audio files share a base name: {audio_by_name[key].name}, {path.name}")
        audio_by_name[key] = path

    samples: dict[str, tuple[Path, str]] = {}
    missing: list[str] = []
    with (dataset_dir / "samples_metadata.csv").open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            name = row["sample_name"].strip()
            type_id = row["type_id"].strip()
            if type_id not in drum_types:
                raise ValueError(f"Unknown type_id {type_id!r} for sample {name}")

            path = audio_by_name.get(name.casefold())
            if path is None:
                missing.append(name)
            else:
                sample_id = row["sample_id"].strip()
                if not sample_id or sample_id in samples:
                    raise ValueError(f"Missing or duplicate sample_id for sample {name}")
                samples[sample_id] = (path, drum_types[type_id])

    return samples, missing


def main() -> int:
    try:
        drum_types = load_types(DATASET_DIR / "samples_types.csv")
        samples, missing = load_samples(DATASET_DIR, drum_types)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        print(f"Could not read the dataset: {error}")
        return 1

    counts = Counter(label for _, label in samples)
    print("Labeled audio files found:")
    for label in drum_types.values():
        print(f"  {label}: {counts[label]}")
    print(f"Total: {len(samples)}")
    print(f"Missing files: {len(missing)}")
    for name in missing:
        print(f"  {name}")
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
