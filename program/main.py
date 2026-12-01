import csv
from pathlib import Path

import matplotlib.pyplot as plt
import soundfile as sf
from matplotlib.ticker import MaxNLocator, PercentFormatter

from audio_features import DB_RANGE, FREQUENCY_EDGES_HZ, HOP_LENGTH, log_spectrogram
from load_audio import SAMPLE_RATE
from load_dataset import DATASET_DIR, load_samples_by_id, load_types
from prepare_batches import DEFAULT_DURATION_SECONDS, load_clip
from sort_audio import sort_wavs
from train_model import DEFAULT_EPOCHS, EpochMetrics, train


Sample = tuple[Path, str]


def show_spectrograms(samples: list[tuple[str, Sample]]) -> None:
    clip_length = round(DEFAULT_DURATION_SECONDS * SAMPLE_RATE)
    spectrograms = [
        log_spectrogram(load_clip(path, clip_length)) for _, (path, _) in samples
    ]
    columns = min(3, len(samples))
    rows = (len(samples) + columns - 1) // columns
    fig, grid = plt.subplots(
        rows,
        columns,
        squeeze=False,
        sharex=True,
        sharey=True,
        figsize=(8, 4.5) if columns == 1 else (11, 3.1 * rows),
        layout="constrained",
    )
    axes = grid.ravel()
    frame_seconds = HOP_LENGTH / SAMPLE_RATE
    max_frequency_khz = FREQUENCY_EDGES_HZ[-1] / 1000
    for ax, (sample_id, (path, label)), values in zip(axes, samples, spectrograms):
        image = ax.imshow(
            values,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            extent=(-frame_seconds / 2, (values.shape[1] - 0.5) * frame_seconds, 0, max_frequency_khz),
            cmap="magma",
            vmin=-DB_RANGE,
            vmax=0,
        )
        ax.set_title(f"{label} | ID {sample_id}\n{path.name}", fontsize=10)
        ax.set_xlim(0, clip_length / SAMPLE_RATE)
    for ax in axes[len(samples):]:
        fig.delaxes(ax)

    fig.supxlabel("Time from onset (s)")
    fig.supylabel("Frequency (kHz)")
    fig.colorbar(image, ax=axes[:len(samples)].tolist(), label="Level relative to peak (dB)")
    fig.canvas.manager.set_window_title("Drum Sorter - Spectrograms")
    plt.show(block=True)


def show_training_graph(history: list[EpochMetrics]) -> None:
    epochs = range(1, len(history) + 1)
    fig, (mse_ax, accuracy_ax) = plt.subplots(
        2, 1, sharex=True, figsize=(8, 7), layout="constrained"
    )
    fig.suptitle("Training and Validation Metrics")

    mse_ax.plot(epochs, [entry.train_mse for entry in history], label="Train")
    mse_ax.plot(epochs, [entry.validation_mse for entry in history], label="Validation")
    mse_ax.set_ylabel("Probability MSE")

    accuracy_ax.plot(epochs, [entry.train_accuracy for entry in history], label="Train")
    accuracy_ax.plot(epochs, [entry.validation_accuracy for entry in history], label="Validation")
    accuracy_ax.set_ylabel("Accuracy")
    accuracy_ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    accuracy_ax.set_ylim(top=1.0)
    accuracy_ax.set_xlabel("Epoch")
    accuracy_ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    for ax in (mse_ax, accuracy_ax):
        ax.grid(alpha=0.25)
        ax.legend()
    fig.canvas.manager.set_window_title("Drum Sorter - Training Curves")
    plot_class_accuracy(history)
    plt.show(block=True)


def plot_class_accuracy(history: list[EpochMetrics]) -> None:
    labels = list(history[0].validation_class_recall)
    epochs = range(1, len(history) + 1)
    columns = min(3, len(labels))
    rows = (len(labels) + columns - 1) // columns
    fig, grid = plt.subplots(
        rows, columns, squeeze=False, sharex=True, sharey=True,
        figsize=(11, 5.8), layout="constrained",
    )
    axes = grid.ravel()
    for ax, label in zip(axes, labels):
        ax.plot(epochs, [entry.train_class_recall[label] for entry in history], ".-", label="Train")
        ax.plot(epochs, [entry.validation_class_recall[label] for entry in history], ".--", label="Validation")
        ax.set_title(label)
        ax.grid(alpha=0.25)
    for ax in axes[len(labels):]:
        fig.delaxes(ax)
    for ax in axes[len(labels) - columns:len(labels)]:
        ax.tick_params(labelbottom=True)

    axes[0].set_ylim(-0.02, 1.02)
    axes[0].set_yticks((0, 0.25, 0.5, 0.75, 1.0))
    axes[0].yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle("Accuracy by Drum Type")
    fig.supxlabel("Epoch")
    fig.supylabel("Correct predictions within class")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right upper")
    fig.canvas.manager.set_window_title("Drum Sorter - Accuracy by Drum Type")


def train_from_menu() -> None:
    value = input(f"Enter any positive whole number of epochs, or press Enter for {DEFAULT_EPOCHS}: ").strip()
    try:
        epochs = int(value) if value else DEFAULT_EPOCHS
        if epochs < 1:
            raise ValueError
    except ValueError:
        print("Enter a positive whole number of epochs.")
        return

    try:
        history = train(epochs)
        show_training_graph(history)
    except (OSError, ValueError, RuntimeError, KeyError, csv.Error, sf.SoundFileError) as error:
        print(f"Training failed: {error}")


def run_menu(samples: dict[str, Sample], examples: list[tuple[str, Sample]]) -> None:
    while True:
        print("\n1 - View a sample spectrogram by ID")
        print("2 - View one spectrogram per drum type")
        print("3 - Train the model and view training curves")
        print("4 - Sort WAV files and clear for_sorting")
        print("0 - Exit")
        choice = input("Select an option: ").strip()

        if choice == "0":
            return
        if choice == "3":
            train_from_menu()
            continue
        if choice == "4":
            try:
                sort_wavs()
            except (OSError, ValueError, RuntimeError, KeyError) as error:
                print(f"Sorting failed: {error}")
            continue
        if choice in ("1", "2") and not samples:
            print("No samples are available in the dataset.")
            continue
        if choice == "1":
            sample_id = input(f"Sample ID (for example, {examples[0][0]}): ").strip()
            sample = samples.get(sample_id)
            if sample is None:
                print(f"No sample found with ID {sample_id!r}.")
                continue
            selection = [(sample_id, sample)]
        elif choice == "2":
            selection = examples
        else:
            print("Enter 1, 2, 3, 4, or 0.")
            continue

        try:
            show_spectrograms(selection)
        except (OSError, ValueError, sf.SoundFileError) as error:
            print(f"Could not show the spectrogram: {error}")


def main() -> int:
    try:
        drum_types = load_types(DATASET_DIR / "samples_types.csv")
        samples, missing = load_samples_by_id(DATASET_DIR, drum_types)
    except (OSError, ValueError, KeyError, csv.Error) as error:
        print(f"Could not read the dataset: {error}")
        drum_types, samples, missing = {}, {}, []
    if missing:
        print(f"Missing files: {len(missing)}")

    first_by_type = {}
    for sample_id, sample in samples.items():
        first_by_type.setdefault(sample[1], (sample_id, sample))
    examples = [first_by_type[label] for label in drum_types.values() if label in first_by_type]
    try:
        run_menu(samples, examples)
    except (EOFError, KeyboardInterrupt):
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
