import argparse
import csv
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from audio_features import DB_RANGE
from load_dataset import DATASET_DIR, load_samples, load_types
from prepare_batches import iter_batches
from prepare_spectrogram_batches import iter_spectrogram_batches
from split_dataset import DEFAULT_SEED, Sample, split_samples


MODEL_PATH = Path(__file__).resolve().with_name("drum_model.pt")
DEFAULT_EPOCHS = 50
DEFAULT_BATCH_SIZE = 32
INITIAL_LEARNING_RATE = 0.0003
FINAL_LEARNING_RATE = 0.00003


@dataclass(frozen=True)
class EpochMetrics:
    train_mse: float
    validation_mse: float
    train_accuracy: float
    validation_accuracy: float
    train_class_recall: dict[str, float]
    validation_class_recall: dict[str, float]


class DrumCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 12, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(12),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(12, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 6)),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(48 * 4 * 6, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers((features + DB_RANGE) / DB_RANGE)


def prepare_tensors(samples: list[Sample], class_ids: dict[str, int]) -> TensorDataset:
    audio_batches = iter_batches(samples, class_ids, shuffle=False)
    features, labels = [], []
    for batch, targets in iter_spectrogram_batches(audio_batches):
        features.append(torch.from_numpy(batch))
        labels.append(torch.from_numpy(targets))
    return TensorDataset(torch.cat(features), torch.cat(labels))


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    class_weights: torch.Tensor,
    device: torch.device,
) -> float:
    model.train()
    criterion = nn.CrossEntropyLoss(weight=class_weights, reduction="sum")
    total_loss = torch.zeros((), device=device)
    total_weight = torch.zeros((), device=device)

    for features, targets in loader:
        features, targets = features.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        weighted_loss = criterion(model(features), targets)
        weight = class_weights[targets].sum()
        (weighted_loss / weight).backward()
        optimizer.step()
        total_loss += weighted_loss.detach()
        total_weight += weight

    return (total_loss / total_weight).item()


@torch.inference_mode()
def evaluate(
    model: nn.Module, loader: DataLoader, num_classes: int, device: torch.device
) -> tuple[torch.Tensor, float]:
    model.eval()
    confusion = torch.zeros((num_classes, num_classes), dtype=torch.int64, device=device)
    squared_error = torch.zeros((), device=device)
    for features, targets in loader:
        targets = targets.to(device)
        probabilities = model(features.to(device)).softmax(dim=1)
        expected = F.one_hot(targets, num_classes).to(probabilities.dtype)
        squared_error += F.mse_loss(probabilities, expected, reduction="sum")

        pairs = targets * num_classes + probabilities.argmax(dim=1)
        confusion += torch.bincount(pairs, minlength=num_classes**2).reshape_as(confusion)
    mse = squared_error.item() / (len(loader.dataset) * num_classes)
    return confusion.cpu(), mse


def class_scores(confusion: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    correct = confusion.diag()
    actual = confusion.sum(dim=1)
    predicted = confusion.sum(dim=0)
    recall = correct / actual.clamp_min(1)
    f1 = (2 * correct) / (actual + predicted).clamp_min(1)
    return recall, f1


def save_checkpoint(path: Path, checkpoint: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
        temporary_path = Path(file.name)
    try:
        torch.save(checkpoint, temporary_path)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def train(
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    output: Path = MODEL_PATH,
) -> list[EpochMetrics]:
    if epochs < 1 or batch_size < 1:
        raise ValueError("Epoch count and batch size must be greater than zero")
    torch.manual_seed(DEFAULT_SEED)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    drum_types = load_types(DATASET_DIR / "samples_types.csv")
    samples, missing = load_samples(DATASET_DIR, drum_types)
    if missing:
        raise ValueError(f"The dataset is missing {len(missing)} files. First missing sample: {missing[0]}")
    splits = split_samples(samples)
    class_ids = {label: index for index, label in enumerate(drum_types.values())}
    for name in ("train", "validation"):
        if {label for _, label in splits[name]} != set(class_ids) or not splits[name]:
            raise ValueError(f"The {name} split must contain samples from every class")

    print(
        f"Preparing spectrograms: train {len(splits['train'])}, "
        f"validation {len(splits['validation'])}. Device: {device}.",
        flush=True,
    )
    training = prepare_tensors(splits["train"], class_ids)
    validation = prepare_tensors(splits["validation"], class_ids)
    train_loader = DataLoader(training, batch_size=batch_size, shuffle=True)
    train_eval_loader = DataLoader(training, batch_size=batch_size, generator=torch.Generator())
    validation_loader = DataLoader(validation, batch_size=batch_size)

    counts = torch.bincount(training.tensors[1]).float().to(device)
    class_weights = (counts.mean() / counts).sqrt()
    model = DrumCNN(len(class_ids)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=INITIAL_LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs - 1), eta_min=FINAL_LEARNING_RATE
    )
    best_f1 = -1.0
    best_epoch = 0
    best_confusion = None
    history: list[EpochMetrics] = []

    for epoch in range(1, epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, class_weights, device)
        train_confusion, train_mse = evaluate(model, train_eval_loader, len(class_ids), device)
        confusion, validation_mse = evaluate(model, validation_loader, len(class_ids), device)
        train_accuracy = (train_confusion.trace() / train_confusion.sum()).item()
        validation_accuracy = (confusion.trace() / confusion.sum()).item()
        train_recall, _ = class_scores(train_confusion)
        validation_recall, f1 = class_scores(confusion)
        history.append(EpochMetrics(
            train_mse=train_mse,
            validation_mse=validation_mse,
            train_accuracy=train_accuracy,
            validation_accuracy=validation_accuracy,
            train_class_recall=dict(zip(class_ids, train_recall.tolist())),
            validation_class_recall=dict(zip(class_ids, validation_recall.tolist())),
        ))
        macro_f1 = f1.mean().item()
        print(
            f"Epoch {epoch}/{epochs} | LR {scheduler.get_last_lr()[0]:.6f} | train loss {loss:.4f} | "
            f"train MSE {train_mse:.4f} | validation MSE {validation_mse:.4f} | "
            f"train accuracy {train_accuracy:.1%} | validation accuracy {validation_accuracy:.1%} | "
            f"macro-F1 {macro_f1:.3f}",
            flush=True,
        )
        if macro_f1 > best_f1:
            weights = {name: value.detach().cpu() for name, value in model.state_dict().items()}
            save_checkpoint(output, {
                "model_state_dict": weights,
                "class_ids": class_ids,
                "epoch": epoch,
                "validation_macro_f1": macro_f1,
                "validation_accuracy": validation_accuracy,
            })
            best_f1, best_epoch, best_confusion = macro_f1, epoch, confusion
        if epoch < epochs:
            scheduler.step()

    recall, f1 = class_scores(best_confusion)
    print(f"Best epoch: {best_epoch}, macro-F1 {best_f1:.3f}")
    for name, index in class_ids.items():
        print(f"  {name:<11} recall {recall[index]:.1%}, F1 {f1[index]:.3f}")
    print(f"Model saved to: {output}")
    return history


def main() -> int:
    parser = argparse.ArgumentParser(description="Train a neural network to classify drum samples")
    parser.add_argument(
        "--epochs", type=int, default=DEFAULT_EPOCHS,
        help="Number of training epochs, any positive integer (default: %(default)s)",
    )
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--output", type=Path, default=MODEL_PATH)
    args = parser.parse_args()
    try:
        train(args.epochs, args.batch_size, args.output)
    except (OSError, ValueError, KeyError, csv.Error, sf.SoundFileError) as error:
        parser.exit(1, f"Could not train the model: {error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
