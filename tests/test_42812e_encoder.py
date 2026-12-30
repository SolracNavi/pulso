"""Protección del codificador incremental.

Una validación previa encontró dos huecos en las pruebas
del codificador: ninguna detectaba la salida **desordenada** (grupos
de transferencia en orden inverso) ni el **regreso accidental** al codificador
de lote completo. Este módulo añade:

- PRUEBA A: ``generate()`` produce más de 50 tramas numeradas en el orden exacto,
  sin duplicación, sin pérdida, con continuidad entre grupos y conservando el
  último grupo incompleto (49, 50, 51, 99, 100, 101 y 157 tramas).
- PRUEBA B: ``generate()`` ejercita la ruta incremental (``encode``/``_encode_step_fn``)
  y falla si se invoca ``encode_batch()`` (lote completo).

Motor y memoria simulados; sin GPU real ni pesos. No se buscan cadenas en el
código fuente: cada prueba ejercita el comportamiento del punto de entrada real.
"""
from __future__ import annotations

import numpy as np
import pytest

from inference.engine import AUDIO_RVQ, FRAME_SAMPLES, MRT3Engine, OFFLINE_ALIGNMENT_FRAMES


class _StepOutput:
    def __init__(self, values):
        self.values = values


class _OrderedSystem:
    """Sistema de generación simulado: cada paso emite una trama numerada.

    La primera muestra de cada trama de salida codifica el índice de la trama
    (0, 1, 2, …), lo que permite verificar el orden exacto de salida.
    """

    def __init__(self):
        self.counter = -1

    def init_state(self, seed):
        return object()

    def _build_conditioning(self, *a, **k):
        return object(), object()

    def _jit_streaming_step(self, *a, **k):
        self.counter += 1
        arr = np.zeros((1, FRAME_SAMPLES, 2), np.float32)
        arr[0, 0, 0] = float(self.counter)
        arr[0, 0, 1] = float(self.counter)
        return _StepOutput(arr), object(), None


def _make_generate_engine(*, with_encoder: bool = False) -> MRT3Engine:
    e = MRT3Engine.__new__(MRT3Engine)
    e.cfg_scales = {'musiccoca': 1.4, 'audio': 0.6, 'role': 3.6}
    e.temperature = 1.0
    e.top_k = 30
    e._seed = 0
    e._params = {}
    e._system = _OrderedSystem()
    if with_encoder:
        # Encoder incremental simulado (retardo causal de 1 trama, compensado
        # dentro de ``encode``): la salida del paso i es la trama i-1.
        e._encoder_init_state = -1

        def _step(x, state):
            x = np.asarray(x)
            cur = int(x[0, 0, 0])
            out = np.full((1, 1, AUDIO_RVQ), state, dtype=np.int32)
            return out, cur

        e._encode_step_fn = _step
    return e


def _numbered_wave(num_frames: int) -> np.ndarray:
    """Audio estéreo [T, 2] donde cada trama codifica su índice en la muestra 0."""
    total = num_frames * FRAME_SAMPLES
    wav = np.zeros((total, 2), dtype=np.float32)
    for i in range(num_frames):
        wav[i * FRAME_SAMPLES, 0] = float(i)
    return wav


def _decoded_frame_indices(waveform) -> np.ndarray:
    """Índices de trama recuperados de la primera muestra de cada trama de salida."""
    samples = np.asarray(waveform.samples)
    first = samples[::FRAME_SAMPLES, 0] * 32768.0
    return np.rint(first).astype(np.int64)


# --------------------------------------------------------------------------- #
# PRUEBA A — orden de salida, continuidad y último grupo incompleto
# --------------------------------------------------------------------------- #
# `generate()` aplica la compensación temporal offline
# al final: antepone silencio de ``OFFLINE_ALIGNMENT_FRAMES`` tramas (sin
# pre-roll) y descarta las últimas ``OFFLINE_ALIGNMENT_FRAMES`` tramas, conservando
# el número exacto de tramas. Por tanto la salida decodificada es
# ``[silencio ×7] + [0 .. N-8]``. Estas pruebas verifican el **orden exacto** del
# cuerpo (sin duplicación, sin pérdida, continuidad entre grupos y conservación
# del último grupo incompleto) y que el comienzo es silencio (sin ``wrap``).
@pytest.mark.parametrize('num_frames', [49, 50, 51, 99, 100, 101, 157])
def test_generate_outputs_frames_in_order(num_frames):
    e = _make_generate_engine()
    tokens = np.zeros((num_frames, AUDIO_RVQ), np.int32)

    wav, _ = e.generate(input_tokens=tokens, role=None)

    # Número exacto de muestras (una trama de 40 ms por trama de entrada).
    assert wav.num_samples == num_frames * FRAME_SAMPLES
    decoded = _decoded_frame_indices(wav)
    assert decoded.shape == (num_frames,)
    # Comienzo compensado: silencio (sin envolver el final al comienzo).
    assert np.array_equal(decoded[:OFFLINE_ALIGNMENT_FRAMES],
                          np.zeros(OFFLINE_ALIGNMENT_FRAMES, dtype=decoded.dtype))
    # Cuerpo: orden exacto 0..N-8, sin duplicación ni pérdida (cubre la
    # continuidad entre grupos y la conservación del último grupo incompleto).
    assert np.array_equal(decoded[OFFLINE_ALIGNMENT_FRAMES:],
                          np.arange(num_frames - OFFLINE_ALIGNMENT_FRAMES))


def test_generate_continuity_across_group_boundaries():
    # 101 tramas = dos grupos completos de 50 + un grupo incompleto de 1: la
    # frontera entre grupos (trama 49→50 y 99→100) debe ser continua tras la
    # compensación (el cuerpo conserva el orden sin saltos ni repeticiones).
    e = _make_generate_engine()
    wav, _ = e.generate(input_tokens=np.zeros((101, AUDIO_RVQ), np.int32), role=None)
    decoded = _decoded_frame_indices(wav)
    body = decoded[OFFLINE_ALIGNMENT_FRAMES:]
    assert body[42] == 42 and body[43] == 43      # 49→50 originales, desplazadas
    assert body[92] == 92 and body[93] == 93      # 99→100 originales, desplazadas


def test_generate_preserves_last_incomplete_group():
    # 157 = 3×50 + 7: el último grupo incompleto (7 tramas) se conserva en el
    # cuerpo; al descartarse las últimas 7 tramas para compensar, el cuerpo acaba
    # exactamente en la trama 149 (sin pérdida adicional ni recorte inesperado).
    e = _make_generate_engine()
    wav, _ = e.generate(input_tokens=np.zeros((157, AUDIO_RVQ), np.int32), role=None)
    decoded = _decoded_frame_indices(wav)
    assert decoded.shape == (157,)
    body = decoded[OFFLINE_ALIGNMENT_FRAMES:]
    assert np.array_equal(body, np.arange(157 - OFFLINE_ALIGNMENT_FRAMES))


# --------------------------------------------------------------------------- #
# PRUEBA B — generate() usa la ruta incremental (no encode_batch)
# --------------------------------------------------------------------------- #
def test_generate_uses_incremental_not_batch():
    e = _make_generate_engine(with_encoder=True)
    # Si generate() volviera al codificador de lote completo, invocaría
    # ``_encode_fn`` (que falla a propósito). La ruta incremental usa
    # ``_encode_step_fn`` y no lo invoca.
    def boom(x):
        raise AssertionError('generate() no debe usar encode_batch() (lote completo)')

    e._encode_fn = boom

    wav_in = _numbered_wave(3)
    wav, _ = e.generate(input_audio=wav_in, role=None)
    assert wav.num_samples == 3 * FRAME_SAMPLES
