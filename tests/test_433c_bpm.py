"""Tempo fiable.

Ruido, un único golpe, rubato y acordes sostenidos no deben presentarse como
tempo fiable por el mero hecho de producir un número. El detector distingue ahora
``detected`` (estimación con periodicidad clara) de ``uncertain`` (pulso incierto),
``silence`` (sin señal) y ``error``. La distinción se basa en
``TEMPO_CLARITY_FLOOR`` (pico de autocorrelación normalizada del envelope de
onsets), reproducible y sin inventar porcentajes de confianza.
"""
from __future__ import annotations

import numpy as np

from audio.analysis import TEMPO_CLARITY_FLOOR, detect_tempo

SR = 48000


def _metronome(bpm: float, dur: float = 5.0) -> np.ndarray:
    n = int(SR * dur)
    y = np.zeros(n, dtype=np.float32)
    step = int(round(SR * 60.0 / bpm))
    y[::step] = 1.0
    return y


def _single_hit(dur: float = 5.0) -> np.ndarray:
    y = np.zeros(int(SR * dur), dtype=np.float32)
    y[len(y) // 2] = 1.0
    return y


def _rubato(dur: float = 5.0) -> np.ndarray:
    """Impulsos con tempo que se ensancha (rubato): periodicidad ambigua."""
    y = np.zeros(int(SR * dur), dtype=np.float32)
    t = 0.0
    i = 0
    while t < dur and i < 30:
        idx = int(t * SR)
        if idx < len(y):
            y[idx] = 1.0
        t += 0.5 + 0.02 * i
        i += 1
    return y


def _sustained_chord(dur: float = 5.0) -> np.ndarray:
    """Un acorde con un único ataque y sostenido (sin periodicidad)."""
    y = 0.5 * np.ones(int(SR * dur), dtype=np.float32)
    y[:100] = 1.0
    return y


def test_metronome_still_detected():
    # El umbral de claridad no debe degradar la detección de un pulso real.
    for bpm in (60, 90, 120, 160):
        d = detect_tempo(_metronome(bpm), SR)
        assert d['status'] == 'detected', (bpm, d)


def test_single_hit_is_uncertain():
    d = detect_tempo(_single_hit(), SR)
    assert d['status'] == 'uncertain', d
    assert d['bpm'] is None


def test_rubato_is_uncertain():
    d = detect_tempo(_rubato(), SR)
    assert d['status'] == 'uncertain', d
    assert d['bpm'] is None


def test_sustained_chord_is_not_reliable():
    d = detect_tempo(_sustained_chord(), SR)
    assert d['status'] in ('uncertain', 'no_pulse'), d
    assert d['bpm'] is None


def test_silence_and_error_remain_distinct():
    assert detect_tempo(np.zeros(SR * 3, np.float32), SR)['status'] == 'silence'
    # La constante pura sigue siendo 'no_pulse' (sin transitorios), no 'uncertain'.
    assert detect_tempo(np.full(SR * 3, 0.5, np.float32), SR)['status'] == 'no_pulse'


def test_clarity_floor_is_documented_constant():
    assert isinstance(TEMPO_CLARITY_FLOOR, float)
    assert 0.0 < TEMPO_CLARITY_FLOOR < 1.0
