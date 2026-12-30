"""Monitoreo de niveles de audio: dBFS, saturación y realimentación."""
from __future__ import annotations

import numpy as np

_EPS = 1e-9


def rms_dbfs(samples: np.ndarray) -> float:
    """RMS en dBFS de un bloque de audio float32 [-1, 1]."""
    rms = float(np.sqrt(np.mean(np.square(np.asarray(samples, dtype=np.float32)))))
    return 20.0 * np.log10(max(rms, _EPS))


def peak_dbfs(samples: np.ndarray) -> float:
    """Pico en dBFS."""
    peak = float(np.max(np.abs(np.asarray(samples, dtype=np.float32))))
    return 20.0 * np.log10(max(peak, _EPS))


def clipping_count(samples: np.ndarray, threshold: float = 0.99) -> int:
    """Número de muestras que alcanzan el umbral de saturación."""
    return int(np.count_nonzero(np.abs(np.asarray(samples, dtype=np.float32)) >= threshold))


def is_silent(samples: np.ndarray, threshold_dbfs: float = -60.0) -> bool:
    """True si el bloque está por debajo del umbral de silencio."""
    return rms_dbfs(samples) < threshold_dbfs


def output_leakage(input_samples: np.ndarray, output_samples: np.ndarray) -> float:
    """Estimación simple de cuánto del acompañamiento se cuela en la entrada.

    Usa la correlación normalizada entre entrada y salida en bloques cortos.
    Devuelve 0..1 (0 = sin fuga, 1 = fuga total). Útil para detectar
    realimentación (el parlante suena en el micrófono del instrumento).
    """
    a = np.asarray(input_samples, dtype=np.float32)
    b = np.asarray(output_samples, dtype=np.float32)
    n = min(a.shape[0], b.shape[0])
    if n == 0:
        return 0.0
    a = a[:n]
    b = b[:n]
    a = a - a.mean(axis=0, keepdims=True)
    b = b - b.mean(axis=0, keepdims=True)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + _EPS
    corr = np.sum(a * b) / denom
    return float(np.clip(abs(corr), 0.0, 1.0))
