import os
import subprocess
from pathlib import Path
from pickle import UnpicklingError

import soundfile as sf
import torch

from audio_features import log_spectrogram
from load_audio import SAMPLE_RATE
from prepare_batches import DEFAULT_DURATION_SECONDS, load_clip
from train_model import MODEL_PATH, DrumCNN


PROJECT_DIR = Path(__file__).resolve().parent.parent
CLASS_FOLDERS = {
    "Clap": "clap",
    "Closed Hat": "closed_hat",
    "Kick": "kick",
    "Open Hat": "open_hat",
    "Snare": "snare",
}


def load_classifier(model_path: Path) -> tuple[DrumCNN, dict[int, str]]:
    try:
        checkpoint = torch.load(model_path, map_location="cpu", weights_only=True)
    except FileNotFoundError as error:
        raise ValueError(f"Model not found at {model_path}. Train it with option 3 first.") from error
    except (EOFError, UnpicklingError) as error:
        raise ValueError(f"Could not read the model checkpoint at {model_path}.") from error

    class_ids = checkpoint["class_ids"]
    if (not isinstance(class_ids, dict) or set(class_ids) != set(CLASS_FOLDERS)
            or set(class_ids.values()) != set(range(len(CLASS_FOLDERS)))):
        raise ValueError("The model checkpoint has unexpected drum classes.")

    model = DrumCNN(len(class_ids))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, {index: CLASS_FOLDERS[label] for label, index in class_ids.items()}


def move_wav(source: Path, folder: Path) -> Path:
    destination = folder / source.name
    suffix = 2
    while True:
        if not os.path.lexists(destination):
            try:
                return source.rename(destination)
            except FileExistsError:
                pass
        destination = folder / f"{source.stem}_{suffix}{source.suffix}"
        suffix += 1


def raise_scan_error(error: OSError) -> None:
    raise error


def recycle_inbox_contents(inbox: Path) -> None:
    if not any(inbox.iterdir()):
        return
    script = """
        $ErrorActionPreference = 'Stop'
        Add-Type -AssemblyName Microsoft.VisualBasic
        foreach ($entry in Get-ChildItem -LiteralPath $env:DRUM_SORTER_INBOX -Force) {
            if ($entry.PSIsContainer) {
                [Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory(
                    $entry.FullName, 'OnlyErrorDialogs', 'SendToRecycleBin', 'ThrowException')
            } else {
                [Microsoft.VisualBasic.FileIO.FileSystem]::DeleteFile(
                    $entry.FullName, 'OnlyErrorDialogs', 'SendToRecycleBin', 'ThrowException')
            }
        }
    """
    result = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command", script],
        env={**os.environ, "DRUM_SORTER_INBOX": str(inbox)},
        capture_output=True,
        text=True,
        errors="replace",
    )
    if result.returncode or any(inbox.iterdir()):
        details = result.stderr.strip()
        raise OSError(f"Could not empty {inbox.name} using the Recycle Bin. {details}".strip())
    print(f"Cleared {inbox.name}. Remaining items were sent to the Recycle Bin.")


@torch.inference_mode()
def sort_wavs(
    inbox: Path = PROJECT_DIR / "for_sorting",
    output: Path = PROJECT_DIR / "sorted",
    model_path: Path = MODEL_PATH,
) -> None:
    if inbox.is_symlink() or os.path.isjunction(inbox):
        raise ValueError("The sorting inbox must be a regular directory.")
    inbox = inbox.resolve()
    if output.resolve().is_relative_to(inbox):
        raise ValueError("The output directory must be outside the sorting inbox.")
    inbox.mkdir(exist_ok=True)
    wavs = []
    for root, directories, filenames in os.walk(inbox, onerror=raise_scan_error):
        folder = Path(root)
        directories[:] = sorted(
            name for name in directories
            if not (folder / name).is_symlink() and not os.path.isjunction(folder / name)
        )
        for name in sorted(filenames):
            path = folder / name
            if path.suffix.lower() == ".wav" and not path.is_symlink() and path.is_file():
                wavs.append(path)

    moved = 0
    if wavs:
        model, folders_by_id = load_classifier(model_path)
        for folder_name in CLASS_FOLDERS.values():
            (output / folder_name).mkdir(parents=True, exist_ok=True)

        clip_length = round(DEFAULT_DURATION_SECONDS * SAMPLE_RATE)
        for path in wavs:
            relative_path = path.relative_to(inbox)
            try:
                features = log_spectrogram(load_clip(path, clip_length))
                class_id = model(torch.from_numpy(features)[None, None]).argmax(dim=1).item()
                destination = move_wav(path, output / folders_by_id[class_id])
            except (OSError, ValueError, sf.SoundFileError) as error:
                print(f"Could not sort {relative_path}: {error}")
                continue
            moved += 1
            print(f"{relative_path} -> {destination.relative_to(output)}")

    if wavs:
        print(f"Moved {moved} of {len(wavs)} WAV files.")
    else:
        print(f"No WAV files found in {inbox.name}.")
    recycle_inbox_contents(inbox)
