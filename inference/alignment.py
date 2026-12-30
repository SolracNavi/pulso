"""Compensación temporal offline de la salida generada.

El motor MRT3 devuelve el acompañamiento **7 tramas (280 ms) adelantado** respecto
de la referencia (anticipación entrenada de 8 tramas − 1 trama de retardo del
decodificador; el retardo del codificador incremental ya queda compensado en
``inference.engine.encode``). Para archivos offline ese adelanto se deshace
retrasando la salida 7 tramas, **conservando la duración exacta** y sin modificar
el audio original de referencia, sin ``time-stretch``, sin cuantización y sin
correlación adaptativa por clip.

Reglas (ver ``docs/offline-alignment.md``):

- **Sin pre-roll**: se antepone silencio de 7 tramas y se descartan las últimas
  7 tramas de la salida. La duración se conserva exactamente.
- **Con pre-roll**: las 7 tramas que completan el comienzo son las **últimas 7
  tramas generadas durante el pre-roll** (no silencio). Si el pre-roll generó
  menos de 7 tramas, se antepone silencio para las posiciones que el pre-roll no
  alcanza a cubrir (combinación documentada de material disponible y silencio).
- **No hay ``wrap`` circular**: nunca se traslada el final de la canción al
  comienzo ni se duplican tramas.

Esta compensación se aplica **únicamente** a la generación de archivos offline
(``MRT3Engine.generate`` y la demo). El transporte en vivo no se compensa.
"""
from __future__ import annotations

import numpy as np

from audio.constants import (
    FRAME_SAMPLES,
    OFFLINE_ALIGNMENT_FRAMES,
    OFFLINE_ALIGNMENT_MS,
    OFFLINE_ALIGNMENT_SAMPLES,
    SAMPLE_RATE,
)

# Versión de la estrategia de alineación. Se registra en los metadatos de las
# generaciones nuevas para distinguirlas de material anterior, sin migración
# retroactiva automática.
ALIGNMENT_STRATEGY = 'offline_frame_shift_v1'


def alignment_metadata() -> dict:
    """Metadatos de la compensación temporal aplicada a una generación offline.

    Estructura mínima requerida por la Estrategia,
    compensación en milisegundos, en muestras y en tramas, y la frecuencia de
    muestreo de referencia.
    """
    return {
        'strategy': ALIGNMENT_STRATEGY,
        'applied_ms': OFFLINE_ALIGNMENT_MS,
        'applied_samples': OFFLINE_ALIGNMENT_SAMPLES,
        'applied_frames': OFFLINE_ALIGNMENT_FRAMES,
        'sample_rate': SAMPLE_RATE,
    }


def _build_head(
    head_samples: int,
    channels: int,
    dtype,
    pre_roll_tail: np.ndarray | None,
    alignment_frames: int,
    frame_samples: int,
) -> np.ndarray:
    """Construye las ``head_samples`` primeras muestras de la salida compensada.

    La posición ``p`` (0 ≤ p < tramas de cabecera) corresponde al instante
    ``p`` de la referencia. Ese instante lo generó la trama de pre-roll
    ``P - alignment_frames + p``, donde ``P`` es el número de tramas de pre-roll
    disponibles. Si ese índice es negativo (el pre-roll no llegó a cubrirlo), se
    usa silencio. Por tanto:

    - pre-roll con ≥ ``alignment_frames`` tramas → las últimas ``alignment_frames``
      tramas del pre-roll, en orden.
    - pre-roll con ``P < alignment_frames`` tramas → silencio para las primeras
      ``alignment_frames - P`` posiciones y luego las ``P`` tramas de pre-roll.
    - sin pre-roll → silencio.
    """
    head = np.zeros((head_samples, channels), dtype=dtype)
    if head_samples == 0 or pre_roll_tail is None:
        return head
    pre_roll_tail = np.asarray(pre_roll_tail)
    if pre_roll_tail.ndim != 2 or pre_roll_tail.shape[1] != channels:
        raise ValueError(
            f'pre_roll_tail debe ser [T, {channels}] y no '
            f'{pre_roll_tail.shape!r}'
        )
    pre_frames = pre_roll_tail.shape[0] // frame_samples
    if pre_frames == 0:
        return head
    valid_start = max(0, alignment_frames - pre_frames)
    for p in range(valid_start, head_samples // frame_samples):
        src = (pre_frames - alignment_frames + p) * frame_samples
        dst = p * frame_samples
        head[dst:dst + frame_samples] = pre_roll_tail[src:src + frame_samples]
    return head


def align_offline_output(
    output: np.ndarray,
    *,
    pre_roll_tail: np.ndarray | None = None,
    alignment_frames: int = OFFLINE_ALIGNMENT_FRAMES,
    frame_samples: int = FRAME_SAMPLES,
) -> np.ndarray:
    """Retrasa ``output`` ``alignment_frames`` tramas conservando la duración exacta.

    Args:
        output: salida generada, shape ``[N*frame_samples, canales]`` (la salida
            del motor es siempre un múltiplo entero de ``frame_samples``).
        pre_roll_tail: últimas tramas de salida generadas durante el pre-roll,
            shape ``[P*frame_samples, canales]`` con ``P ≤ alignment_frames``, o
            ``None`` si no hubo pre-roll (se usa silencio).
        alignment_frames: tramas de compensación (7 por defecto).
        frame_samples: muestras por trama (1920 a 48 kHz).

    Returns:
        ndarray del mismo dtype y del mismo número de muestras que ``output``,
        con la salida retrasada ``alignment_frames`` tramas.
    """
    output = np.asarray(output)
    if output.ndim != 2:
        raise ValueError(
            f'la salida debe ser estéreo [T, canales] y no {output.shape!r}'
        )
    channels = output.shape[1]
    n_samples = output.shape[0]
    if n_samples % frame_samples != 0:
        raise ValueError(
            'la salida no es un múltiplo entero de la trama '
            f'({n_samples} muestras vs {frame_samples} por trama)'
        )
    align_samples = alignment_frames * frame_samples
    keep_samples = max(0, n_samples - align_samples)
    head_samples = min(n_samples, align_samples)

    head = _build_head(head_samples, channels, output.dtype, pre_roll_tail,
                       alignment_frames, frame_samples)
    body = output[:keep_samples]
    return np.concatenate([head, body], axis=0)
