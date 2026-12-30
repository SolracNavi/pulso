"""Bloque Codificador incremental offline.

Verifica la equivalencia, alineación temporal y comportamiento de ``encode()``
incremental contra el codificador de lote completo de referencia
(``encode_batch``), usando un paso del encoder **simulado** que reproduce el
retardo causal de 1 trama. Sin GPU real ni pesos.

Clave: el encoder causal emite en el paso ``i`` el token de la trama ``i-1``.
``encode()`` compensa ese retardo añadiendo una trama final de ceros y
descartando la primera salida, de modo que la salida queda alineada con la
entrada (sin desplazamiento de 40 ms).
"""
from __future__ import annotations

import numpy as np
import pytest

from inference.engine import AUDIO_RVQ, FRAME_SAMPLES, MRT3Engine


def _make_fake_engine():
    """Motor sin pesos: paso del encoder simulado con retardo causal de 1 trama.

    Cada trama codifica su índice en la primera muestra. ``step(x, state)``
    devuelve el estado anterior (trama ``i-1``) y guarda la trama actual como
    nuevo estado. ``_encode_fn`` (lote completo) produce directamente los tokens
    de cada trama.
    """
    e = MRT3Engine.__new__(MRT3Engine)
    e._encoder_init_state = -1  # estado inicial: "trama -1" (sin entrada real)

    def _step(x, state):
        x = np.asarray(x)
        cur = int(x[0, 0, 0])  # token de la trama actual
        out = np.full((1, 1, AUDIO_RVQ), state, dtype=np.int32)  # salida = trama i-1
        return out, cur

    e._encode_step_fn = _step

    def _batch(x):
        x = np.asarray(x)  # [1, T, 2]
        n = x.shape[1] // FRAME_SAMPLES
        out = np.zeros((1, n, AUDIO_RVQ), dtype=np.int32)
        for i in range(n):
            out[0, i, :] = int(x[0, i * FRAME_SAMPLES, 0])
        return out

    e._encode_fn = _batch
    return e


def _make_wave(num_frames: int, extra: int = 0) -> np.ndarray:
    """Audio estéreo [T, 2] donde cada trama codifica su índice en la muestra 0."""
    total = num_frames * FRAME_SAMPLES + extra
    wav = np.zeros((total, 2), dtype=np.float32)
    for i in range(num_frames):
        wav[i * FRAME_SAMPLES, 0] = i
    return wav


# --------------------------------------------------------------------------- #
# Equivalencia y alineación
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize('num_frames', [1, 2, 5, 25])
def test_encode_matches_batch_and_is_aligned(num_frames):
    e = _make_fake_engine()
    wav = _make_wave(num_frames)
    inc = e.encode(wav)
    batch = e.encode_batch(wav)
    assert inc.shape == (num_frames, AUDIO_RVQ)
    assert batch.shape == (num_frames, AUDIO_RVQ)
    # Sin desplazamiento: el token de la trama i es i (no i-1 ni i+1).
    assert np.array_equal(inc[:, 0], np.arange(num_frames))
    assert np.array_equal(inc, batch)


def test_encode_does_not_introduce_40ms_shift():
    e = _make_fake_engine()
    wav = _make_wave(4)
    tokens = e.encode(wav)
    # Compensación verificada: la trama 0 de entrada produce el token 0 de salida.
    assert tokens[0, 0] == 0
    assert tokens[1, 0] == 1
    assert tokens[2, 0] == 2
    assert tokens[3, 0] == 3


def test_encode_uses_incremental_not_batch():
    e = _make_fake_engine()
    # Si ``encode()`` usara el lote completo, llamaría a ``_encode_fn`` (que
    # falla a propósito). El camino incremental (paso a paso) no lo invoca.
    def boom(x):
        raise AssertionError('encode() no debe usar el lote completo')

    e._encode_fn = boom
    assert e.encode(_make_wave(3)).shape == (3, AUDIO_RVQ)


# --------------------------------------------------------------------------- #
# Duración y formas de entrada
# --------------------------------------------------------------------------- #
def test_encode_empty_returns_zero_frames():
    e = _make_fake_engine()
    out = e.encode(np.zeros((0, 2), dtype=np.float32))
    assert out.shape == (0, AUDIO_RVQ)


def test_encode_shorter_than_one_frame():
    e = _make_fake_engine()
    out = e.encode(np.zeros((100, 2), dtype=np.float32))
    assert out.shape == (0, AUDIO_RVQ)


def test_encode_one_extra_sample_truncates():
    e = _make_fake_engine()
    wav = _make_wave(3, extra=1)  # 3 tramas + 1 muestra
    out = e.encode(wav)
    assert out.shape == (3, AUDIO_RVQ)
    assert np.array_equal(out[:, 0], np.arange(3))


def test_encode_non_multiple_duration_truncates():
    e = _make_fake_engine()
    wav = _make_wave(2, extra=100)
    out = e.encode(wav)
    assert out.shape == (2, AUDIO_RVQ)


def test_encode_batch_dim_takes_first():
    e = _make_fake_engine()
    wav = _make_wave(3)
    out = e.encode(wav[np.newaxis])  # [1, T, 2]
    assert out.shape == (3, AUDIO_RVQ)
    assert np.array_equal(out[:, 0], np.arange(3))


def test_encode_mono_duplicates_channels():
    e = _make_fake_engine()
    wav = _make_wave(3)[:, 0]  # [T] mono
    out = e.encode(wav)
    assert out.shape == (3, AUDIO_RVQ)


def test_encode_invalid_ndim_rejected():
    e = _make_fake_engine()
    with pytest.raises(ValueError):
        e.encode(np.zeros((2, 2, 2, 2), dtype=np.float32))


# --------------------------------------------------------------------------- #
# Interfaz pública preservada
# --------------------------------------------------------------------------- #
def test_encode_batch_remains_reference():
    e = _make_fake_engine()
    wav = _make_wave(2)
    # La referencia de lote completo sigue disponible y produce el mismo resultado.
    assert np.array_equal(e.encode_batch(wav), e.encode(wav))


def test_transfer_group_constant_is_documented_internal():
    from inference.engine import OUTPUT_TRANSFER_GROUP_FRAMES
    assert isinstance(OUTPUT_TRANSFER_GROUP_FRAMES, int)
    assert OUTPUT_TRANSFER_GROUP_FRAMES >= 1


# --------------------------------------------------------------------------- #
# Tipos de señal (el retardo causal y su compensación son independientes del
# contenido; se verifican sobre silencio, impulsos, seno y ruido determinista)
# --------------------------------------------------------------------------- #
def _signals(n_frames: int) -> dict[str, np.ndarray]:
    total = n_frames * FRAME_SAMPLES
    silence = np.zeros((total, 2), np.float32)
    impulse_start = np.zeros((total, 2), np.float32)
    impulse_start[0, 0] = 1.0
    impulse_end = np.zeros((total, 2), np.float32)
    impulse_end[-1, 1] = 1.0
    t = np.arange(total, dtype=np.float32)
    sinusoid = np.stack([np.sin(2 * np.pi * 440.0 * t / 48000.0),
                         np.sin(2 * np.pi * 440.0 * t / 48000.0)], axis=-1).astype(np.float32)
    rng = np.random.default_rng(42)
    noise = rng.normal(0, 0.2, (total, 2)).astype(np.float32)
    return {'silencio': silence, 'impulso_inicio': impulse_start,
            'impulso_final': impulse_end, 'seno': sinusoid, 'ruido': noise}


@pytest.mark.parametrize('name', ['silencio', 'impulso_inicio', 'impulso_final',
                                  'seno', 'ruido'])
def test_encode_alignment_holds_for_signal_types(name):
    e = _make_fake_engine()
    wav = _signals(4)[name]
    inc = e.encode(wav)
    batch = e.encode_batch(wav)
    assert inc.shape == (4, AUDIO_RVQ)
    # El contenido no altera la compensación: incremental == lote completo.
    assert np.array_equal(inc, batch)

