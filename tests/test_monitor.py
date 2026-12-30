"""Pruebas del módulo de monitoreo de audio."""
import numpy as np

from audio import monitor


def test_rms_dbfs_silence():
    assert monitor.rms_dbfs(np.zeros(1000, dtype=np.float32)) < -60.0


def test_rms_dbfs_sine():
    t = np.arange(48000) / 48000
    x = 0.5 * np.sin(2 * np.pi * 440 * t)
    # RMS de un seno de amplitud 0.5 = 0.5/sqrt(2) ≈ -9.0 dBFS
    assert -10.5 < monitor.rms_dbfs(x.astype(np.float32)) < -8.5


def test_clipping_count():
    x = np.zeros(1000, dtype=np.float32)
    x[3] = 1.0
    x[7] = -0.995
    assert monitor.clipping_count(x) == 2


def test_is_silent():
    assert monitor.is_silent(np.zeros(1000, dtype=np.float32))


def test_output_leakage_none():
    a = np.random.default_rng(0).normal(0, 0.1, 9600).astype(np.float32)
    b = np.random.default_rng(1).normal(0, 0.1, 9600).astype(np.float32)
    assert monitor.output_leakage(a, b) < 0.3


def test_output_leakage_full():
    a = np.random.default_rng(0).normal(0, 0.1, 9600).astype(np.float32)
    assert monitor.output_leakage(a, a.copy()) > 0.9
