import argparse
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from load_dataset import AUDIO_EXTENSIONS


SAMPLE_RATE = 44_100


def load_audio(path: Path) -> np.ndarray:
    if path.suffix.lower() not in AUDIO_EXTENSIONS:
        raise ValueError("Expected a WAV or MP3 file")

    frames, source_rate = sf.read(path, dtype="float32", always_2d=True)
    if frames.size == 0:
        raise ValueError("The file contains no audio samples")
    if not np.isfinite(frames).all():
        raise ValueError("The file contains non-finite audio values")

    waveform = frames.mean(axis=1)
    if source_rate != SAMPLE_RATE:
        divisor = gcd(SAMPLE_RATE, source_rate)
        waveform = resample_poly(waveform, SAMPLE_RATE // divisor, source_rate // divisor)
    return waveform.astype(np.float32, copy=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert WAV or MP3 files to waveform arrays")
    parser.add_argument("files", nargs="+", type=Path, metavar="FILE")
    args = parser.parse_args()

    status = 0
    for path in args.files:
        try:
            waveform = load_audio(path)
        except (OSError, ValueError, sf.SoundFileError) as error:
            print(f"{path}: {error}")
            status = 1
            continue

        print(path.name)
        print(f"  Mono, {SAMPLE_RATE} Hz, {waveform.size / SAMPLE_RATE:.3f} s")
        print(f"  Array shape: {waveform.shape}, dtype: {waveform.dtype}")
        print(f"  First samples: {np.array2string(waveform[:10], precision=5)}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
