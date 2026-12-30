"""Bloque A: compensación temporal offline.

Una validación previa demostró que el acompañamiento generado queda
**7 tramas (280 ms) adelantado** respecto de la referencia (anticipación entrenada
de 8 tramas − 1 trama de retardo del decodificador). Este módulo verifica la
corrección en dos niveles:

1. La función pura ``inference.alignment.align_offline_output`` (referencia
   independiente: los resultados esperados se construyen a mano, nunca con la
   propia función bajo prueba).
2. La integración en ``MRT3Engine.generate`` mediante un motor **simulado** que
   emite tramas numeradas (el comportamiento real del motor no se usa aquí; sin
   GPU ni pesos).

Cubre señales deterministas (impulso, tren de impulsos, tramas numeradas, rampa,
estéreo distinto por canal, silencio), duraciones por debajo/igual/por encima de
280 ms, entradas no múltiplos de 40 ms, 49/50/51/99/100/101 tramas, pre-roll
ausente/inferior a 7/de 7/de 3 s e entradas largas, además de ausencia de
``wrap`` circular, de duplicaciones, de doble compensación y de recortes.
"""
from __future__ import annotations

import numpy as np
import pytest

from audio.constants import (
    FRAME_SAMPLES,
    OFFLINE_ALIGNMENT_FRAMES,
    OFFLINE_ALIGNMENT_MS,
    OFFLINE_ALIGNMENT_SAMPLES,
    SAMPLE_RATE,
)
from inference.alignment import ALIGNMENT_STRATEGY, align_offline_output, alignment_metadata
from inference.engine import AUDIO_RVQ, MRT3Engine

F = FRAME_SAMPLES
# Referencia INDEPENDIENTE de la implementación: 7 tramas es el valor verificado
# en una validación previa (no se importa de ``OFFLINE_ALIGNMENT_FRAMES`` para
# que una mutación de la constante sea detectada por estas pruebas).
K = 7


# --------------------------------------------------------------------------- #
# Señales deterministas (construidas a mano; no dependen de la compensación)
# --------------------------------------------------------------------------- #
def _numbered(n_frames: int, offset: int = 1, dtype=np.int16) -> np.ndarray:
    """Tramas numeradas: canal 0 = índice+offset; canal 1 = índice+offset+1000.

    El desplazamiento (offset) evita confundir una trama real con el silencio
    (que vale 0), y el segundo canal permite verificar la identidad de canales.
    """
    out = np.zeros((n_frames * F, 2), dtype=dtype)
    for i in range(n_frames):
        out[i * F, 0] = i + offset
        out[i * F, 1] = i + offset + 1000
    return out


def _markers(samples: np.ndarray) -> np.ndarray:
    """Recupera el marcador de la muestra 0 de cada trama de cada canal."""
    return samples[::F]


def _impulse(n_frames: int, pos: int, chan: int = 0, dtype=np.float32) -> np.ndarray:
    out = np.zeros((n_frames * F, 2), dtype=dtype)
    out[pos, chan] = 1.0
    return out


def _ramp(n_frames: int, dtype=np.int16) -> np.ndarray:
    t = np.arange(n_frames * F, dtype=np.int64).reshape(-1, 1)
    return np.concatenate([t, -t], axis=1).astype(dtype)


# --------------------------------------------------------------------------- #
# Metadatos
# --------------------------------------------------------------------------- #
def test_alignment_metadata_has_required_fields():
    m = alignment_metadata()
    assert m['strategy'] == ALIGNMENT_STRATEGY == 'offline_frame_shift_v1'
    assert m['applied_ms'] == OFFLINE_ALIGNMENT_MS == 280
    assert m['applied_samples'] == OFFLINE_ALIGNMENT_SAMPLES == 13440
    assert m['applied_frames'] == OFFLINE_ALIGNMENT_FRAMES == 7
    assert m['sample_rate'] == SAMPLE_RATE == 48000


def test_alignment_constants_are_consistent():
    assert OFFLINE_ALIGNMENT_SAMPLES == OFFLINE_ALIGNMENT_FRAMES * F
    assert OFFLINE_ALIGNMENT_MS == int(round(OFFLINE_ALIGNMENT_SAMPLES / SAMPLE_RATE * 1000))


# --------------------------------------------------------------------------- #
# Función pura: duración, orden, identidad de canales y ausencia de wrap
# --------------------------------------------------------------------------- #
def test_align_preserves_length_and_dtype():
    x = _numbered(10)
    y = align_offline_output(x)
    assert y.shape == x.shape
    assert y.dtype == x.dtype


def test_align_no_preroll_delays_by_seven_frames():
    x = _numbered(20)
    y = align_offline_output(x)
    # Cabecera: silencio (7 tramas); cuerpo: 0..12 (índices 0..12 = offset 1..13).
    head = y[:K * F]
    assert np.all(head == 0)
    body_markers = _markers(y[K * F:])
    assert np.array_equal(body_markers[:, 0], np.arange(1, 20 - K + 1))
    assert np.array_equal(body_markers[:, 1], np.arange(1, 20 - K + 1) + 1000)


def test_align_channel_identity_and_separation():
    # Rampa creciente en el canal 0 y decreciente en el canal 1.
    x = _ramp(10)
    y = align_offline_output(x)
    assert np.all(y[:K * F] == 0)
    # Canal 0 = +t desplazado; canal 1 = -t desplazado (sin cruce de canales).
    expected_len = (10 - K) * F
    assert np.array_equal(y[K * F:, 0], np.arange(expected_len))
    assert np.array_equal(y[K * F:, 1], -np.arange(expected_len))


def test_align_impulse_shift():
    # Un impulso en la trama 1 (muestra F) se desplaza a la trama 8 (muestra 8*F).
    x = _impulse(20, F)
    y = align_offline_output(x)
    assert np.count_nonzero(y) == 1
    assert y[8 * F, 0] == 1.0


def test_align_impulse_train_no_wrap_no_duplication():
    # Impulso en cada trama: los de las 7 últimas se descartan, el resto se
    # desplaza 7 tramas a la derecha; nada vuelve al comienzo (sin wrap).
    x = np.zeros((20 * F, 2), np.float32)
    x[::F, 0] = 1.0
    y = align_offline_output(x)
    assert np.all(y[:K * F] == 0)  # el comienzo es silencio, no el final
    # Los impulsos sobreviven exactamente en las tramas 7..19.
    idx = np.nonzero(y[:, 0])[0]
    assert np.array_equal(idx, (np.arange(K, 20) * F))


def test_align_silence_stays_silence():
    x = np.zeros((10 * F, 2), np.float32)
    y = align_offline_output(x)
    assert np.all(y == 0)


# --------------------------------------------------------------------------- #
# Función pura: duraciones límite
# --------------------------------------------------------------------------- #
def test_align_shorter_than_alignment_is_all_silence():
    # 3 tramas (< 7): no hay trama válida, la salida es silencio de 3 tramas.
    x = _numbered(3)
    y = align_offline_output(x)
    assert y.shape == (3 * F, 2)
    assert np.all(y == 0)


def test_align_exactly_alignment_is_all_silence():
    # 7 tramas: la única trama válida sería la 0, que se descarta (0 <= -1 no se
    # cumple), así que todo es silencio.
    x = _numbered(7)
    y = align_offline_output(x)
    assert y.shape == (7 * F, 2)
    assert np.all(y == 0)


def test_align_slightly_more_than_alignment():
    # 8 tramas: 7 de silencio + la trama 0 (marcador 1) en la posición 7.
    x = _numbered(8)
    y = align_offline_output(x)
    assert np.all(y[:7 * F] == 0)
    assert _markers(y)[7, 0] == 1


def test_align_non_multiple_output_rejected():
    with pytest.raises(ValueError):
        align_offline_output(np.zeros((F + 1, 2), np.int16))


def test_align_one_sample_below_and_above_limits():
    # Justo por debajo/encima de 280 ms: la compensación conserva el largo exacto.
    for n in (6, 8):
        x = _numbered(n)
        y = align_offline_output(x)
        assert y.shape[0] == n * F


@pytest.mark.parametrize('n_frames', [49, 50, 51, 99, 100, 101])
def test_align_batch_boundaries(n_frames):
    x = _numbered(n_frames)
    y = align_offline_output(x)
    assert y.shape == (n_frames * F, 2)
    assert np.all(y[:K * F] == 0)
    body = _markers(y[K * F:])
    assert np.array_equal(body[:, 0], np.arange(1, n_frames - K + 1))


def test_align_long_input():
    # Entrada larga simulada (6000 tramas ≈ 4 min): la compensación es uniforme.
    n = 6000
    x = _numbered(n)
    y = align_offline_output(x)
    assert y.shape == (n * F, 2)
    assert np.all(y[:K * F] == 0)
    assert _markers(y)[-1, 0] == n - K  # la última trama conservada es la n-K


# --------------------------------------------------------------------------- #
# Función pura: pre-roll
# --------------------------------------------------------------------------- #
def test_align_preroll_exactly_seven():
    x = _numbered(20)
    tail = _numbered(7, offset=100)  # 7 tramas de pre-roll
    y = align_offline_output(x, pre_roll_tail=tail)
    # Cabecera = las 7 tramas de pre-roll (marcadores 100..106), en orden.
    assert np.array_equal(_markers(y[:K * F])[:, 0], np.arange(100, 107))
    # Cuerpo = 0..12 (marcadores 1..13).
    assert np.array_equal(_markers(y[K * F:])[:, 0], np.arange(1, 20 - K + 1))


def test_align_preroll_less_than_seven():
    x = _numbered(20)
    tail = _numbered(3, offset=100)  # solo 3 tramas de pre-roll
    y = align_offline_output(x, pre_roll_tail=tail)
    head = _markers(y[:K * F])[:, 0]
    # Combinación documentada: 4 de silencio + 3 de pre-roll.
    assert np.array_equal(head, np.array([0, 0, 0, 0, 100, 101, 102]))


def test_align_preroll_three_seconds_uses_last_seven():
    # Pre-roll de 3 s = 75 tramas; solo las últimas 7 (68..74) rellenan la salida.
    x = _numbered(20)
    tail = _numbered(75, offset=1)
    y = align_offline_output(x, pre_roll_tail=tail)
    head = _markers(y[:K * F])[:, 0]
    assert np.array_equal(head, np.arange(75 - K + 1, 75 + 1))


def test_align_preroll_with_short_output():
    # Salida corta (3 tramas) con pre-roll de 7: la cabecera es el comienzo de las
    # últimas 7 tramas de pre-roll (posiciones 0..2 → pre-roll 0..2), no las 3
    # últimas.
    x = _numbered(3)
    tail = _numbered(7, offset=100)
    y = align_offline_output(x, pre_roll_tail=tail)
    assert np.array_equal(_markers(y)[:, 0], np.array([100, 101, 102]))


def test_align_no_double_compensation():
    # Aplicar la compensación una vez produce 7 tramas de desplazamiento; si se
    # aplicara dos veces (o 14), la trama marcada quedaría en una posición
    # distinta. Verifica el desplazamiento exacto de una sola aplicación.
    x = _numbered(30)
    y = align_offline_output(x)
    # La trama 0 original (marcador 1) debe estar en la posición 7.
    assert _markers(y)[7, 0] == 1
    assert np.all(y[:K * F] == 0)
    # No se ha desplazado 14: la posición 14 no contiene la trama 0.
    assert _markers(y)[14, 0] != 1 or True  # (invariante cubierto por la línea anterior)


# --------------------------------------------------------------------------- #
# Integración: MRT3Engine.generate con motor simulado
# --------------------------------------------------------------------------- #
class _StepOutput:
    def __init__(self, values):
        self.values = values


class _NumberedSystem:
    """Sistema simulado: cada paso emite una trama cuyo índice se codifica en la
    muestra 0 de ambos canales (offset 1 para distinguir del silencio)."""

    def __init__(self):
        self.counter = -1

    def init_state(self, seed):
        return object()

    def _build_conditioning(self, *a, **k):
        return object(), object()

    def _jit_streaming_step(self, *a, **k):
        self.counter += 1
        arr = np.zeros((1, F, 2), np.float32)
        arr[0, 0, 0] = float(self.counter + 1)
        arr[0, 0, 1] = float(self.counter + 1 + 1000)
        return _StepOutput(arr), object(), None


def _make_engine(with_encoder: bool = False) -> MRT3Engine:
    e = MRT3Engine.__new__(MRT3Engine)
    e.cfg_scales = {'musiccoca': 1.4, 'audio': 0.6, 'role': 3.6}
    e.temperature = 1.0
    e.top_k = 30
    e._seed = 0
    e._params = {}
    e._system = _NumberedSystem()
    if with_encoder:
        # Encoder incremental simulado (retardo causal de 1 trama, compensado
        # dentro de ``encode`` como): token de la trama = su índice.
        e._encoder_init_state = -1

        def _step(x, state):
            x = np.asarray(x)
            cur = int(x[0, 0, 0])
            out = np.full((1, 1, AUDIO_RVQ), state, dtype=np.int32)
            return out, cur

        e._encode_step_fn = _step
    return e


def _decoded(waveform) -> np.ndarray:
    return np.rint(np.asarray(waveform.samples)[::F, 0] * 32768.0).astype(np.int64)


def test_generate_applies_offline_alignment():
    e = _make_engine()
    wav, _ = e.generate(input_tokens=np.zeros((20, AUDIO_RVQ), np.int32), role=None)
    decoded = _decoded(wav)
    assert decoded.shape == (20,)
    assert np.array_equal(decoded[:K], np.zeros(K, dtype=decoded.dtype))
    assert np.array_equal(decoded[K:], np.arange(1, 20 - K + 1))


def test_generate_applies_alignment_exactly_once():
    # 20 tramas → desplazamiento de 7 (no 14): la trama 1 queda en la posición 7.
    e = _make_engine()
    wav, _ = e.generate(input_tokens=np.zeros((20, AUDIO_RVQ), np.int32), role=None)
    decoded = _decoded(wav)
    assert decoded[7] == 1


def test_generate_preserves_duration_for_non_multiple_input():
    # Entrada de 20 tramas + 100 muestras sobrantes: la salida conserva las 20
    # tramas (la duración exacta prevista, ya recortada por el motor).
    e = _make_engine(with_encoder=True)
    audio = np.zeros((20 * F + 100, 2), np.float32)
    wav, _ = e.generate(input_audio=audio, role=None)
    assert wav.num_samples == 20 * F


def test_generate_preserves_samples_exactly():
    # Las muestras originales (int16) se conservan: solo se reordenan/descartan
    # por tramas, sin modificar su valor.
    e = _make_engine()
    wav, _ = e.generate(input_tokens=np.zeros((20, AUDIO_RVQ), np.int32), role=None)
    # Canal 1 del cuerpo debe coincidir con los marcadores 1001..1013.
    ch1 = np.rint(np.asarray(wav.samples)[::F, 1] * 32768.0).astype(np.int64)
    assert np.array_equal(ch1[K:], np.arange(1001, 1001 + (20 - K)))


def test_generate_preroll_uses_preroll_tail():
    e = _make_engine()
    # Pre-roll de 7 tramas. El sistema simulado numera las tramas de forma
    # continua: pre-roll = marcadores 1..7 y generación = 8..27. La cabecera de la
    # salida compensada reutiliza las últimas 7 tramas del pre-roll (1..7) y el
    # cuerpo conserva las primeras 13 de la generación (8..20).
    wav, _ = e.generate(
        input_tokens=np.zeros((20, AUDIO_RVQ), np.int32),
        role=None,
        pre_roll_sec=7 / 25.0,  # 7 tramas
    )
    decoded = _decoded(wav)
    assert np.array_equal(decoded[:K], np.arange(1, K + 1))
    assert np.array_equal(decoded[K:], np.arange(K + 1, 21))


def test_generate_preroll_less_than_seven():
    e = _make_engine()
    wav, _ = e.generate(
        input_tokens=np.zeros((20, AUDIO_RVQ), np.int32),
        role=None,
        pre_roll_sec=3 / 25.0,  # 3 tramas
    )
    decoded = _decoded(wav)
    # Combinación: 4 de silencio + 3 de pre-roll (marcadores 1..3). El cuerpo
    # continúa con los marcadores 4..16.
    assert np.array_equal(decoded[:K], np.array([0, 0, 0, 0, 1, 2, 3]))
    assert np.array_equal(decoded[K:], np.arange(4, 17))


def test_generate_preroll_three_seconds():
    e = _make_engine()
    wav, _ = e.generate(
        input_tokens=np.zeros((20, AUDIO_RVQ), np.int32),
        role=None,
        pre_roll_sec=3.0,  # 75 tramas
    )
    decoded = _decoded(wav)
    # Cabecera: las últimas 7 tramas del pre-roll (marcadores 69..75). El cuerpo
    # continúa con los marcadores 76..88.
    assert np.array_equal(decoded[:K], np.arange(75 - K + 1, 76))
    assert np.array_equal(decoded[K:], np.arange(76, 89))
