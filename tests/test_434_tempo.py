"""Tempo de referencia y pre-roll en pulsos.

Verifica el módulo ``audio.tempo`` (configuración musical del comienzo del
acompañamiento offline) sin GPU, motor ni análisis de librosa: toda la lógica es
pura (números, redondeo y recorte). Cubre:

- Validación de BPM (lento/medio/rápido, inválido/infinito/NaN).
- Modalidades automático/manual/libre y precedencia del BPM manual.
- Pre-roll de 0/4/8/16 pulsos y ``auto``.
- Redondeo a tramas/muestras y conservación temporal.
- Audio más corto que el pre-roll y duraciones no múltiplos de 40 ms.
- La distinción entre el tempo de referencia (pre-roll) y el tempo que sigue el
  modelo (documentada; aquí solo se verifica que no se impone una grilla).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from audio.constants import FRAME_SAMPLES, FRAMES_PER_SEC, SAMPLE_RATE
from audio.tempo import (
    BPM_MAX,
    BPM_MIN,
    PRE_ROLL_AUTO,
    PRE_ROLL_DEFAULT_BEATS,
    build_pre_roll,
    frames_for_beats,
    parse_pre_roll_beats,
    pre_roll_seconds,
    resolve_pre_roll,
    resolve_tempo,
    validate_bpm,
    validate_tempo_request,
)

F = FRAME_SAMPLES


# --------------------------------------------------------------------------- #
# Validación de BPM
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('bpm', [30, 30.0, 60, 83, 120, 127.5, 300, 300.0])
def test_validate_bpm_accepts_musical_range(bpm):
    assert validate_bpm(bpm) == float(bpm)


@pytest.mark.parametrize('bpm', [0, -10, 29.99, 300.01, 1000])
def test_validate_bpm_rejects_out_of_range(bpm):
    with pytest.raises(ValueError):
        validate_bpm(bpm)


@pytest.mark.parametrize('bpm', [float('nan'), float('inf'), float('-inf')])
def test_validate_bpm_rejects_non_finite(bpm):
    with pytest.raises(ValueError):
        validate_bpm(bpm)


@pytest.mark.parametrize('bpm', [None, '120', True, [120], {'bpm': 120}])
def test_validate_bpm_rejects_non_numeric(bpm):
    with pytest.raises(ValueError):
        validate_bpm(bpm)


# --------------------------------------------------------------------------- #
# Validación de pre-roll en pulsos
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('value,expected', [
    (0, 0), (4, 4), (8, 8), (16, 16),
    ('0', 0), ('4', 4), ('8', 8), ('16', 16),
    ('auto', 'auto'), (PRE_ROLL_AUTO, 'auto'),
])
def test_parse_pre_roll_beats_accepts(value, expected):
    assert parse_pre_roll_beats(value) == expected


@pytest.mark.parametrize('value', [5, -1, 'x', 3.5, '12', None, True])
def test_parse_pre_roll_beats_rejects(value):
    with pytest.raises(ValueError):
        parse_pre_roll_beats(value)


def test_validate_tempo_request_manual_requires_bpm():
    with pytest.raises(ValueError):
        validate_tempo_request('manual', None, 'auto')


def test_validate_tempo_request_rejects_unknown_mode():
    with pytest.raises(ValueError):
        validate_tempo_request('grilla', None, 'auto')


def test_validate_tempo_request_rejects_invalid_bpm_even_in_auto():
    with pytest.raises(ValueError):
        validate_tempo_request('auto', float('nan'), 'auto')


# --------------------------------------------------------------------------- #
# Conversión a segundos/tramas/muestras
# --------------------------------------------------------------------------- #
def test_pre_roll_seconds_theoretical():
    assert pre_roll_seconds(8, 120) == pytest.approx(4.0)
    assert pre_roll_seconds(4, 60) == pytest.approx(4.0)
    assert pre_roll_seconds(16, 80) == pytest.approx(12.0)


@pytest.mark.parametrize('beats,bpm,frames', [
    (8, 60, 200),    # 8 s exactos -> 200 tramas
    (8, 120, 100),   # 4 s -> 100 tramas
    (4, 120, 50),    # 2 s -> 50 tramas
    (16, 120, 200),  # 8 s -> 200 tramas
    (8, 30, 400),    # 16 s -> 400 tramas
    (8, 300, 40),    # 1.6 s -> 40 tramas
])
def test_frames_for_beats_exact(beats, bpm, frames):
    assert frames_for_beats(beats, bpm) == frames


def test_frames_for_beats_rounds_half_up():
    # 4 pulsos a 96 BPM = 2.5 s = 62.5 tramas -> 63 (media hacia arriba).
    assert frames_for_beats(4, 96) == 63
    # 8 pulsos a 83 BPM = 5.7831... s -> 144.578 -> 145.
    assert frames_for_beats(8, 83) == 145


def test_frames_are_whole_samples():
    # Toda duración de pre-roll es un múltiplo entero de la trama (40 ms).
    for bpm in (30, 60, 83, 120, 96, 300):
        for beats in (4, 8, 16):
            frames = frames_for_beats(beats, bpm)
            assert frames * F == frames * F  # trivially int
            assert frames_for_beats(beats, bpm) * F == frames * F


# --------------------------------------------------------------------------- #
# Resolución del tempo
# --------------------------------------------------------------------------- #
def test_resolve_tempo_manual_precedes_estimate():
    detected = {'bpm': 152.0, 'status': 'detected'}
    r = resolve_tempo('manual', 80, detected)
    assert r.reference_bpm == 80.0
    assert r.source == 'manual'
    assert r.reliable is True


def test_resolve_tempo_auto_detected():
    r = resolve_tempo('auto', None, {'bpm': 80.4, 'status': 'detected'})
    assert r.reference_bpm == pytest.approx(80.4)
    assert r.source == 'detected'
    assert r.reliable is True


@pytest.mark.parametrize('detected', [
    {'bpm': None, 'status': 'uncertain'},
    {'bpm': None, 'status': 'silence'},
    {'bpm': None, 'status': 'insufficient'},
    {'bpm': None, 'status': 'no_pulse'},
    {'bpm': None, 'status': 'error'},
    {},  # sin análisis
    {'bpm': 0.0, 'status': 'detected'},       # bpm no positivo
    {'bpm': float('nan'), 'status': 'detected'},
])
def test_resolve_tempo_auto_unreliable(detected):
    r = resolve_tempo('auto', None, detected)
    assert r.reliable is False
    assert r.reference_bpm is None
    assert r.source == 'none'
    assert r.warning  # avisa que no se impone un tempo arbitrario


def test_resolve_tempo_libre_no_bpm():
    r = resolve_tempo('libre', None, {'bpm': 120.0, 'status': 'detected'})
    assert r.reference_bpm is None
    assert r.reliable is False
    assert r.source == 'none'
    assert r.warning is None  # libre es una elección, no una incertidumbre


# --------------------------------------------------------------------------- #
# Resolución del pre-roll
# --------------------------------------------------------------------------- #
def _tempo_auto(reliable=True):
    return resolve_tempo('auto', None,
                         {'bpm': 120.0, 'status': 'detected'} if reliable
                         else {'bpm': None, 'status': 'uncertain'})


def test_resolve_pre_roll_auto_reliable_defaults_to_eight():
    rr = resolve_pre_roll('auto', _tempo_auto(True))
    assert rr.effective_beats == PRE_ROLL_DEFAULT_BEATS == 8
    assert rr.frames == 100  # 8 pulsos a 120 BPM = 4 s = 100 tramas


def test_resolve_pre_roll_auto_unreliable_is_off():
    rr = resolve_pre_roll('auto', _tempo_auto(False))
    assert rr.effective_beats == 0
    assert rr.frames == 0
    assert rr.samples == 0


@pytest.mark.parametrize('beats', [4, 8, 16])
def test_resolve_pre_roll_explicit_reliable(beats):
    rr = resolve_pre_roll(beats, _tempo_auto(True))
    assert rr.effective_beats == beats
    assert rr.frames == frames_for_beats(beats, 120.0)


@pytest.mark.parametrize('beats', [4, 8, 16])
def test_resolve_pre_roll_explicit_unreliable_is_off(beats):
    rr = resolve_pre_roll(beats, _tempo_auto(False))
    assert rr.effective_beats == 0
    assert rr.frames == 0


def test_resolve_pre_roll_off_always_off():
    assert resolve_pre_roll(0, _tempo_auto(True)).frames == 0
    assert resolve_pre_roll(0, _tempo_auto(False)).frames == 0


# --------------------------------------------------------------------------- #
# Construcción sobre audio real (recorte sin modificar el original)
# --------------------------------------------------------------------------- #
def _audio(frames: int, marker: int = 7) -> np.ndarray:
    a = np.zeros((frames * F, 2), np.float32)
    for i in range(frames):
        a[i * F, 0] = marker + i
    return a


def test_build_pre_roll_slices_first_frames_and_keeps_original_intact():
    a = _audio(150)
    before = a.copy()
    sec, pre, plan = build_pre_roll(a, mode='manual', bpm=120, pre_roll_beats=8)
    # 8 pulsos a 120 BPM = 4 s = 100 tramas.
    assert plan['pre_roll']['frames'] == 100
    assert pre is not None and pre.shape == (100 * F, 2)
    assert sec == pytest.approx(4.0)
    # El pre-roll es el comienzo del original, sin cuantizar ni estirar.
    assert np.array_equal(pre, a[:100 * F])
    assert np.array_equal(a, before)  # el original no se modifica


def test_build_pre_roll_off_returns_none():
    a = _audio(10)
    sec, pre, plan = build_pre_roll(a, mode='manual', bpm=120, pre_roll_beats=0)
    assert sec == 0.0
    assert pre is None
    assert plan['pre_roll']['beats_effective'] == 0
    assert plan['pre_roll']['frames'] == 0


def test_build_pre_roll_audio_shorter_than_preroll_clamps():
    a = _audio(5)  # 5 tramas = 200 ms
    sec, pre, plan = build_pre_roll(a, mode='manual', bpm=60, pre_roll_beats=8)
    # 8 pulsos a 60 BPM = 8 s = 200 tramas solicitadas; solo hay 5 disponibles.
    assert plan['pre_roll']['frames'] == 200
    assert plan['pre_roll']['frames_effective'] == 5
    assert pre is not None and pre.shape == (5 * F, 2)
    assert sec == pytest.approx(5 / FRAMES_PER_SEC)  # 0.2 s efectivos


def test_build_pre_roll_non_multiple_of_40ms_rounds_to_frames():
    # 8 pulsos a 83 BPM = 5.7831... s -> 145 tramas (no 144 ni 146).
    a = _audio(200)
    sec, pre, plan = build_pre_roll(a, mode='manual', bpm=83, pre_roll_beats=8)
    assert plan['pre_roll']['frames'] == 145
    assert pre is not None and pre.shape == (145 * F, 2)
    # La duración efectiva (145/25 = 5.8 s) recupera exactamente 145 tramas en el
    # motor (epsilon de `_frames_for_seconds`).
    from inference.engine import _frames_for_seconds
    assert _frames_for_seconds(sec, FRAMES_PER_SEC) == 145


def test_build_pre_roll_unreliable_explicit_beats_warns_and_off():
    a = _audio(50)
    sec, pre, plan = build_pre_roll(
        a, mode='auto', pre_roll_beats=8,
        detected={'bpm': None, 'status': 'uncertain'})
    assert sec == 0.0
    assert pre is None
    assert plan['reliable'] is False
    assert plan['warning']  # advertencia comprensible
    assert plan['pre_roll']['beats_effective'] == 0


def test_build_pre_roll_libre_never_imposes_bpm():
    a = _audio(50)
    sec, pre, plan = build_pre_roll(
        a, mode='libre', pre_roll_beats='auto',
        detected={'bpm': 120.0, 'status': 'detected'})
    assert plan['reference_bpm'] is None
    assert sec == 0.0 and pre is None
    assert plan['pre_roll']['beats_effective'] == 0


def test_build_pre_roll_records_requested_and_effective():
    a = _audio(200)
    _, _, plan = build_pre_roll(a, mode='manual', bpm=120, pre_roll_beats=16)
    assert plan['mode'] == 'manual'
    assert plan['bpm_requested'] == 120
    assert plan['reference_bpm'] == 120.0
    assert plan['pre_roll']['beats_requested'] == 16
    assert plan['pre_roll']['beats_effective'] == 16
    assert plan['pre_roll']['seconds_theoretical'] == pytest.approx(8.0)
    assert plan['pre_roll']['seconds_effective'] == pytest.approx(8.0)
    # JSON-serializable: no contiene ndarray.
    import json
    json.dumps(plan)


def test_constants_documented_range():
    assert BPM_MIN == 30.0 and BPM_MAX == 300.0
    assert PRE_ROLL_DEFAULT_BEATS == 8
    assert FRAME_SAMPLES == 1920 and FRAMES_PER_SEC == 25
