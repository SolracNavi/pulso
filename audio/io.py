"""Utilidades de entrada/salida de audio."""
from __future__ import annotations

import numpy as np
import soundfile as sf

SAMPLE_RATE = 48_000


def load_audio_mono_to_stereo(
    path: str, target_sr: int = SAMPLE_RATE
) -> tuple[np.ndarray, int]:
    """Carga un archivo de audio a float32 estéreo [-1, 1] a `target_sr`.

    Returns:
        (samples, sample_rate): samples de shape (num_samples, 2).
    """
    data, sr = sf.read(path, dtype='float32', always_2d=True)
    if data.shape[1] == 1:
        data = np.concatenate([data, data], axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]

    if sr != target_sr:
        import resampy
        data = resampy.resample(data.T, sr, target_sr, axis=-1).T

    return data.astype(np.float32), target_sr


def write_audio(path: str, samples: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    """Escribe audio float32 [-1, 1] a un archivo."""
    sf.write(path, samples, sr)
