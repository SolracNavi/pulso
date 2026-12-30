"""Bloque C: reparación del detector de tempo.

Una validación previa demostró que ``/api/analyze`` devolvía BPM 0
en los 87 archivos analizados porque ``librosa.beat.tempo`` ya no existe en la
versión 1.0.1 fijada por el proyecto y la excepción se ocultaba devolviendo 0.
Este módulo verifica que el detector usa la API vigente (``librosa.feature.tempo``)
y distingue los estados posibles: tempo detectado, silencio, señal insuficiente,
señal sin pulso identificable y error interno (sin ocultar la excepción).

Cubre tempos sintéticos conocidos (60–160 BPM), metrónomo, tren de impulsos,
batería sintética, silencio, señal constante, ruido, archivo demasiado corto y
audio estéreo, midiendo por separado el acierto del tempo fundamental, el error
absoluto y las confusiones de doble/mitad de tempo. No se impone un acierto del
100 % y no se presentan las confusiones de octava como aciertos exactos.
"""
from __future__ import annotations

import numpy as np
import pytest
import librosa

from audio.analysis import (
    MIN_TEMPO_DURATION_SEC,
    analyze,
    detect_tempo,
    estimate_tempo,
)

SR = 48000
_TEMPI = (60, 80, 90, 100, 107, 120, 140, 160)


def _metronome(bpm: float, dur: float = 5.0, sr: int = SR, stereo: bool = False) -> np.ndarray:
    """Metrónomo sintético: impulso unitario por pulso a un BPM exacto."""
    n = int(sr * dur)
    y = np.zeros(n, dtype=np.float32)
    step = int(round(sr * 60.0 / bpm))
    if step > 0:
        y[::step] = 1.0
    if stereo:
        y = np.stack([y, 0.9 * y], axis=-1)
    return y


def _impulse_train(bpm: float, dur: float = 5.0) -> np.ndarray:
    # Tren de impulsos con alternancia de canales (identidad estéreo).
    n = int(SR * dur)
    y = np.zeros((n, 2), dtype=np.float32)
    step = int(round(SR * 60.0 / bpm))
    for k, i in enumerate(range(0, n, step)):
        y[i, k % 2] = 1.0
    return y


def _synthetic_drums(bpm: float, dur: float = 5.0) -> np.ndarray:
    """Batería sintética: golpes con decaimiento exponencial + ruido leve."""
    n = int(SR * dur)
    t = np.arange(n, dtype=np.float32) / SR
    y = np.zeros(n, dtype=np.float32)
    step = int(round(SR * 60.0 / bpm))
    for i in range(0, n, step):
        m = min(n - i, SR // 8)
        y[i:i + m] = np.exp(-t[:m] * 30.0)
    rng = np.random.default_rng(0)
    y = y + 0.02 * rng.normal(0, 1, n).astype(np.float32)
    return y


def _is_within(v: float, target: float, tol: float = 0.03) -> bool:
    return abs(v / target - 1.0) < tol


def _classify(bpm: float | None, expected: float) -> str:
    if bpm is None:
        return 'none'
    if _is_within(bpm, expected):
        return 'exact'
    if _is_within(bpm, expected * 2):
        return 'double'
    if _is_within(bpm, expected / 2):
        return 'half'
    return 'other'


# --------------------------------------------------------------------------- #
# Tempo fundamental en tempos conocidos (acierto, error y confusiones separadas)
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('bpm', _TEMPI)
def test_metronome_is_detected_at_fundamental(bpm):
    d = detect_tempo(_metronome(bpm), SR)
    assert d['status'] == 'detected', d
    # Para un metrónomo sintético el detector devuelve el tempo fundamental
    # (dentro del 3 %); no se trata de una confusión de octava.
    assert _is_within(d['bpm'], bpm), (bpm, d)


def test_tempo_accuracy_summary():
    """Mide por separado acierto exacto, error absoluto y confusiones de octava.

    No impone un 100 %: para metrónomos sintéticos se espera acierto exacto en
    prácticamente todos los casos (librosa es determinista con la versión
    fijada), pero se registra la clasificación real sin disfrazar doble/mitad.
    """
    exact, double, half, other = [], [], [], []
    errors = []
    for bpm in _TEMPI:
        d = detect_tempo(_metronome(bpm), SR)
        assert d['status'] == 'detected'
        cat = _classify(d['bpm'], bpm)
        (exact if cat == 'exact' else
         double if cat == 'double' else
         half if cat == 'half' else other).append(bpm)
        if cat == 'exact':
            errors.append(abs(d['bpm'] - bpm))
    # Aceptación funcional: ningún tempo queda sin clasificar y el acierto exacto
    # es mayoritario (sin forzar el 100 %).
    assert not other, f'tempos sin clasificar: {other}'
    assert len(exact) >= len(_TEMPI) - 2, (exact, double, half)
    if errors:
        assert max(errors) < 3.0  # error absoluto máximo < 3 BPM en aciertos


# --------------------------------------------------------------------------- #
# Otras señales: tren de impulsos, batería, estéreo
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('bpm', [90, 120, 140])
def test_impulse_train_detected(bpm):
    d = detect_tempo(_impulse_train(bpm), SR)
    assert d['status'] == 'detected'
    assert _classify(d['bpm'], bpm) in ('exact', 'double', 'half')


@pytest.mark.parametrize('bpm', [80, 100, 120])
def test_synthetic_drums_detected(bpm):
    d = detect_tempo(_synthetic_drums(bpm), SR)
    assert d['status'] == 'detected'
    assert _classify(d['bpm'], bpm) in ('exact', 'double', 'half')


def test_stereo_metronome_detected():
    d = detect_tempo(_metronome(120, stereo=True), SR)
    assert d['status'] == 'detected'
    assert _classify(d['bpm'], 120) in ('exact', 'double', 'half')


# --------------------------------------------------------------------------- #
# Estados distinguidos: silencio, constante, corto, ruido
# --------------------------------------------------------------------------- #
def test_silence_is_silence():
    d = detect_tempo(np.zeros((SR * 3, 2), np.float32), SR)
    assert d['status'] == 'silence'
    assert d['bpm'] is None


def test_constant_signal_is_no_pulse():
    d = detect_tempo(np.full(SR * 3, 0.5, np.float32), SR)
    assert d['status'] == 'no_pulse'
    assert d['bpm'] is None


def test_too_short_is_insufficient():
    d = detect_tempo(np.zeros(int(SR * 0.5), np.float32), SR)
    assert d['status'] == 'insufficient'
    assert d['bpm'] is None


def test_noise_is_uncertain_not_detected():
    # El ruido no debe presentarse como tempo fiable. La claridad
    # del pulso es demasiado débil, así que el detector se abstiene (uncertain).
    d = detect_tempo(np.random.default_rng(0).normal(0, 0.1, SR * 4).astype(np.float32), SR)
    assert d['status'] == 'uncertain', d
    assert d['bpm'] is None


# --------------------------------------------------------------------------- #
# Regresiones: API vigente, excepciones no ocultas, sin NaN/inf, sin BPM 0 global
# --------------------------------------------------------------------------- #
def test_estimate_tempo_uses_current_librosa_api(monkeypatch):
    calls = []

    def spy_tempo(onset_envelope=None, sr=None):
        calls.append(1)
        return np.array([120.0])

    monkeypatch.setattr(librosa.feature, 'tempo', spy_tempo)
    v = estimate_tempo(_metronome(120), SR)
    assert calls, 'no se invocó librosa.feature.tempo'
    assert v > 0


def test_error_is_distinguished_not_hidden(monkeypatch):
    # Una excepción inesperada del analizador produce status='error' (no un 0
    # silencioso), y estimate_tempo devuelve 0.0 para la interfaz numérica.
    def boom(*a, **k):
        raise RuntimeError('analizador roto')

    monkeypatch.setattr(librosa.feature, 'tempo', boom)
    d = detect_tempo(_metronome(120), SR)
    assert d['status'] == 'error'
    assert d['bpm'] is None
    assert estimate_tempo(_metronome(120), SR) == 0.0


def test_metronome_not_zero_for_all_signals():
    # Regresión del defecto original: el BPM no puede ser 0 para toda señal.
    for bpm in (60, 120, 160):
        assert estimate_tempo(_metronome(bpm), SR) > 0


def test_no_nan_or_inf_in_results():
    signals = [
        ('metro', _metronome(120)),
        ('impulso', _impulse_train(120)),
        ('bateria', _synthetic_drums(120)),
        ('silencio', np.zeros(SR * 3, np.float32)),
        ('constante', np.full(SR * 3, 0.5, np.float32)),
        ('corto', np.zeros(SR, np.float32)),
        ('ruido', np.random.default_rng(0).normal(0, 0.1, SR * 4).astype(np.float32)),
    ]
    for name, sig in signals:
        d = detect_tempo(sig, SR)
        b = d['bpm']
        assert b is None or (np.isfinite(b) and b > 0), (name, d)


def test_analyze_exposes_structured_tempo():
    a = analyze(_metronome(120), SR)
    assert 'tempo' in a
    assert a['tempo']['status'] == 'detected'
    assert isinstance(a['bpm'], float)
    assert a['bpm'] > 0
    # Compatibilidad: ``bpm`` numérico y ``tempo.status`` distinguido coexisten.
    assert set(a['tempo']) >= {'bpm', 'status'}


def test_analyze_silence_status():
    a = analyze(np.zeros(SR * 3, np.float32), SR)
    assert a['tempo']['status'] == 'silence'
    assert a['bpm'] == 0.0


def test_min_duration_constant_is_documented():
    assert MIN_TEMPO_DURATION_SEC == 2.0
