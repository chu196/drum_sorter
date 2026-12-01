import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.fft import rfft, rfftfreq
from scipy.signal.windows import hann

from load_audio import SAMPLE_RATE
from prepare_batches import DEFAULT_DURATION_SECONDS, load_clip


FFT_SIZE = 2048
HOP_LENGTH = 441
FREQUENCY_BANDS = 100
DB_RANGE = 80.0
WINDOW = hann(FFT_SIZE, sym=False).astype(np.float32)
FREQUENCY_EDGES_HZ = np.linspace(0.0, SAMPLE_RATE / 2, FREQUENCY_BANDS + 1)
FFT_FREQUENCIES_HZ = rfftfreq(FFT_SIZE, d=1 / SAMPLE_RATE)
BAND_STARTS = np.searchsorted(FFT_FREQUENCIES_HZ, FREQUENCY_EDGES_HZ[:-1])


def log_spectrogram(waveform: np.ndarray) -> np.ndarray:
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim != 1 or waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError("Expected a non-empty 1D waveform with finite values")

    padded = np.pad(waveform, FFT_SIZE // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, FFT_SIZE)[::HOP_LENGTH]
    power = np.abs(rfft(frames * WINDOW, axis=-1)) ** 2
    band_power = np.add.reduceat(power.T, BAND_STARTS, axis=0)

    peak = band_power.max()
    if peak == 0:
        return np.full(band_power.shape, -DB_RANGE, dtype=np.float32)
    minimum = 10.0 ** (-DB_RANGE / 10.0)
    decibels = 10.0 * np.log10(np.maximum(band_power / peak, minimum))
    return np.maximum(decibels, -DB_RANGE)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute linear-frequency spectrograms for WAV or MP3 files")
    parser.add_argument("files", nargs="+", type=Path, metavar="FILE")
    args = parser.parse_args()

    clip_length = round(DEFAULT_DURATION_SECONDS * SAMPLE_RATE)
    status = 0
    for path in args.files:
        try:
            features = log_spectrogram(load_clip(path, clip_length))
        except (OSError, ValueError, sf.SoundFileError) as error:
            print(f"{path}: {error}")
            status = 1
            continue

        print(f"{path.name}: shape {features.shape}, dtype {features.dtype}")
        print(f"  Range: {features.min():.1f} to {features.max():.1f} dB")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
