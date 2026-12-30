"""Tempo de referencia y pre-roll musical.

Este módulo concentra la configuración musical del comienzo del acompañamiento
offline: tres modalidades de tempo (automático, manual, libre), un BPM de
referencia y un pre-roll expresado en **pulsos**.

Distinción fundamental (documentada en ``docs/tempo-y-preroll.md``):

- El BPM (detectado o introducido a mano) es una **referencia** que sirve
  únicamente para dimensionar el pre-roll (cuánto material previo se entrega al
  motor para calentar su contexto). **No** es un control de tempo del motor:
  MRT3 no recibe un tempo como entrada; sigue el pulso real del audio de
  referencia, sin cuantizar, estirar, comprimir ni imponer una grilla rígida.
- El pre-roll se expresa en pulsos y se convierte a **tramas del motor** (40 ms a
  48 kHz). La duración teórica es ``segundos = pulsos × 60 / BPM`` y se redondea
  a la trama más cercana (media hacia arriba), de modo que el pre-roll termina en
  un borde de trama (múltiplo de 1920 muestras).

Este módulo es independiente de librosa/jax y no importa el motor: solo usa
``math``, ``dataclasses`` y las constantes de ``audio.constants``. El análisis
real del tempo (librosa) se mantiene en ``audio.analysis.detect_tempo``; aquí se
consume su resultado (``{'bpm': float|None, 'status': str}``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from audio.constants import FRAMES_PER_SEC, FRAME_SAMPLES

# Rango musical documentado del BPM manual (propuesta inicial de la fase: 30–300).
# Valores fuera de este rango (o no finitos) se rechazan con un error claro.
BPM_MIN = 30.0
BPM_MAX = 300.0

# Modalidades de tempo soportadas.
TEMPO_MODES = ('auto', 'manual', 'libre')

# Pulsos de pre-roll ofrecidos (0 = desactivado).
PRE_ROLL_BEATS = (0, 4, 8, 16)
# Identificador del pre-roll "automático" (elige según la referencia temporal).
PRE_ROLL_AUTO = 'auto'
# Candidato predeterminado cuando existe una referencia temporal fiable
# (preferencia observada en una escucha exploratoria).
PRE_ROLL_DEFAULT_BEATS = 8

# Unidad de pulso (arquitectura para distinguir BPM y unidad de pulso; ver
# sección 8 de la fase). Hoy el pre-roll se mide en pulsos simples (el "beat" de
# un tempo en negras); prepara la futura distinción de compases (p. ej. 6/8
# marcado en negras con puntillo) sin implementar todavía detección de compás.
BEAT_UNIT_DEFAULT = 'beat'


# --------------------------------------------------------------------------- #
# Validación
# --------------------------------------------------------------------------- #
def validate_bpm(bpm) -> float:
    """Valida un BPM manual y devuelve el float (o lanza ``ValueError``).

    Acepta ``int``/``float`` finitos dentro de ``[BPM_MIN, BPM_MAX]``. Rechaza
    ``None``, cadenas, ``NaN``, infinitos, cero y negativos, con un mensaje en
    español sin filtrar valores internos.
    """
    if isinstance(bpm, bool):
        raise ValueError('BPM inválido: el valor debe ser un número')
    if not isinstance(bpm, (int, float)):
        raise ValueError('BPM inválido: el valor debe ser un número finito')
    bpm = float(bpm)
    if not math.isfinite(bpm):
        raise ValueError('BPM inválido: el valor debe ser finito (sin NaN ni infinito)')
    if bpm < BPM_MIN or bpm > BPM_MAX:
        raise ValueError(
            f'BPM inválido: {bpm:g} está fuera del rango musical '
            f'{BPM_MIN:g}–{BPM_MAX:g}')
    return bpm


def parse_pre_roll_beats(value) -> int | str:
    """Normaliza el pre-roll solicitado a un entero de ``PRE_ROLL_BEATS`` o ``'auto'``.

    Acepta ``0/4/8/16`` (entero o cadena) y ``'auto'``. Cualquier otro valor lanza
    ``ValueError``.
    """
    if value == PRE_ROLL_AUTO:
        return PRE_ROLL_AUTO
    if isinstance(value, bool):
        raise ValueError('pre-roll inválido: usá 0, 4, 8, 16 o "auto"')
    if isinstance(value, int) and not isinstance(value, bool):
        beats = value
    elif isinstance(value, str) and value.strip().isdigit():
        beats = int(value.strip())
    else:
        raise ValueError('pre-roll inválido: usá 0, 4, 8, 16 o "auto"')
    if beats not in PRE_ROLL_BEATS:
        raise ValueError(
            f'pre-roll inválido: {beats} no está entre '
            f'{", ".join(str(b) for b in PRE_ROLL_BEATS)}')
    return beats


def validate_tempo_request(mode, bpm, pre_roll_beats) -> None:
    """Valida la combinación completa de parámetros (sin analizar audio).

    Lanza ``ValueError`` para un modo desconocido, un pre-roll desconocido o un
    modo manual sin un BPM válido. No duplica la lógica de negocio: es la
    comprobación de contrato que los endpoints traducen a HTTP 400.
    """
    if mode not in TEMPO_MODES:
        raise ValueError(
            f'modo de tempo inválido: {mode!r} (usá {", ".join(TEMPO_MODES)})')
    parse_pre_roll_beats(pre_roll_beats)
    if mode == 'manual':
        validate_bpm(bpm)  # requiere BPM presente y válido
    elif bpm is not None:
        # Si se pasa un BPM fuera del modo manual se valida igualmente (no se
        # usa, pero un valor inválido no debe pasar en silencio).
        validate_bpm(bpm)


# --------------------------------------------------------------------------- #
# Conversión pulsos -> segundos/tramas/muestras
# --------------------------------------------------------------------------- #
def pre_roll_seconds(beats: int, bpm: float) -> float:
    """Duración teórica del pre-roll en segundos: ``beats × 60 / bpm``."""
    return beats * 60.0 / bpm


def frames_for_beats(beats: int, bpm: float, frames_per_sec: int = FRAMES_PER_SEC) -> int:
    """Tramas enteras para un pre-roll en pulsos (redondeo a la trama más cercana).

    Redondeo documentado: ``round(beats × 60 / bpm × tramas_por_segundo)`` con
    media hacia arriba. Así el pre-roll termina en un borde de trama (40 ms) y la
    conversión es determinista y reproducible, sin perder tramas por coma
    flotante. La duración efectiva se reconstruye como ``frames / frames_per_sec``
    y es exactamente consistente con ``inference.engine._frames_for_seconds``
    (que recupera el mismo número de tramas gracias a su epsilon).
    """
    return max(0, _round_half_up(pre_roll_seconds(beats, bpm) * frames_per_sec))


def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


# --------------------------------------------------------------------------- #
# Resolución del tempo de referencia
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TempoResolution:
    mode: str
    reference_bpm: float | None
    source: str          # 'manual' | 'detected' | 'none'
    reliable: bool
    warning: str | None


def resolve_tempo(mode: str, bpm=None, detected: dict | None = None) -> TempoResolution:
    """Resuelve el tempo de referencia a partir del modo y el análisis disponible.

    ``detected`` es el resultado de ``audio.analysis.detect_tempo`` (o cualquier
    mapping con ``bpm`` y ``status``). Solo se considera fiable un estado
    ``detected`` con BPM finito.

    - ``auto``: usa el análisis disponible; si es fiable informa el BPM, si no lo
      es **no impone** un tempo arbitrario (queda sin referencia fiable y avisa).
    - ``manual``: el BPM del usuario siempre es la referencia (fiable).
    - ``libre``: sin imposición de BPM (nunca fiable, sin advertencia: es una
      elección deliberada del intérprete).
    """
    validate_tempo_request(mode, bpm, PRE_ROLL_AUTO)
    if mode == 'manual':
        return TempoResolution(
            mode='manual', reference_bpm=validate_bpm(bpm), source='manual',
            reliable=True, warning=None)
    if mode == 'libre':
        return TempoResolution(
            mode='libre', reference_bpm=None, source='none',
            reliable=False, warning=None)
    # auto
    detected = detected or {}
    bpm_detected = detected.get('bpm')
    status = detected.get('status')
    if status == 'detected' and isinstance(bpm_detected, (int, float)) \
            and not isinstance(bpm_detected, bool) and math.isfinite(float(bpm_detected)) \
            and float(bpm_detected) > 0:
        return TempoResolution(
            mode='auto', reference_bpm=float(bpm_detected), source='detected',
            reliable=True, warning=None)
    return TempoResolution(
        mode='auto', reference_bpm=None, source='none', reliable=False,
        warning=('tempo incierto: no hay una referencia fiable para preparar '
                 'el comienzo en pulsos; no se impone un tempo arbitrario'))


# --------------------------------------------------------------------------- #
# Resolución del pre-roll
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PreRollResolution:
    requested_beats: int | str
    effective_beats: int
    bpm: float | None
    theoretical_seconds: float | None
    frames: int
    samples: int


def resolve_pre_roll(pre_roll_beats, tempo: TempoResolution) -> PreRollResolution:
    """Resuelve el pre-roll en pulsos efectivos y sus tramas/muestras.

    - ``'auto'``: 8 pulsos si la referencia es fiable; 0 en caso contrario.
    - Pulsos explícitos (4/8/16): se respetan solo con referencia fiable; sin
      referencia fiable se desactivan (0) para no inventar una duración.
    - ``0``: desactivado siempre.
    """
    beats = parse_pre_roll_beats(pre_roll_beats)
    if beats == 0:
        return PreRollResolution(0, 0, tempo.reference_bpm, None, 0, 0)
    if not tempo.reliable or tempo.reference_bpm is None:
        effective = 0
    elif beats == PRE_ROLL_AUTO:
        effective = PRE_ROLL_DEFAULT_BEATS
    else:
        effective = beats
    if effective == 0:
        return PreRollResolution(beats, 0, tempo.reference_bpm, None, 0, 0)
    frames = frames_for_beats(effective, tempo.reference_bpm)
    return PreRollResolution(
        requested_beats=beats,
        effective_beats=effective,
        bpm=tempo.reference_bpm,
        theoretical_seconds=pre_roll_seconds(effective, tempo.reference_bpm),
        frames=frames,
        samples=frames * FRAME_SAMPLES,
    )


# --------------------------------------------------------------------------- #
# Construcción del pre-roll sobre el audio de entrada
# --------------------------------------------------------------------------- #
def build_pre_roll(audio, *, mode: str = 'auto', bpm=None,
                   pre_roll_beats='auto', detected: dict | None = None,
                   frame_samples: int = FRAME_SAMPLES,
                   frames_per_sec: int = FRAMES_PER_SEC) -> tuple[float, object | None, dict]:
    """Resuelve y construye el pre-roll sobre ``audio`` (primeros pulsos, sin modificar).

    Devuelve ``(pre_roll_sec, pre_roll_audio, plan)``:

    - ``pre_roll_sec``: duración efectiva en segundos para pasar a
      ``MRT3Engine.generate(pre_roll_sec=...)`` (0.0 si no hay pre-roll).
    - ``pre_roll_audio``: los primeros ``frames × frame_samples`` muestras de
      ``audio`` (sin cuantizar ni estirar), o ``None`` si no hay pre-roll. Se
      recorta al material disponible si el audio es más corto que el pre-roll.
    - ``plan``: dict JSON-serializable con los parámetros solicitados y efectivos
      para registrar en los metadatos (no incluye el array de audio).

    El ``audio`` de referencia **no se modifica**; solo se toma un recorte de su
    comienzo como contexto de calentamiento.
    """
    validate_tempo_request(mode, bpm, pre_roll_beats)
    tempo = resolve_tempo(mode, bpm, detected)
    rr = resolve_pre_roll(pre_roll_beats, tempo)

    frames_requested = rr.frames
    available_frames = len(audio) // frame_samples
    frames_effective = min(frames_requested, available_frames)

    pre_roll_sec = frames_effective / frames_per_sec if frames_effective else 0.0
    pre_roll_audio = None
    if frames_effective:
        pre_roll_audio = audio[:frames_effective * frame_samples]

    # Advertencia combinada: tempo no fiable Y se pidieron pulsos explícitos.
    warning = tempo.warning
    if not tempo.reliable and rr.requested_beats not in (0, PRE_ROLL_AUTO):
        warning = (
            'tempo incierto: no hay una referencia fiable, así que el pre-roll '
            'en pulsos se desactiva; corregí el tempo a mano o usá el modo libre')

    plan = {
        'mode': tempo.mode,
        'bpm_requested': None if mode != 'manual' else bpm,
        'reference_bpm': tempo.reference_bpm,
        'source': tempo.source,
        'reliable': tempo.reliable,
        'warning': warning,
        'pre_roll': {
            'beats_requested': rr.requested_beats,
            'beats_effective': rr.effective_beats,
            'seconds_theoretical': (round(rr.theoretical_seconds, 6)
                                    if rr.theoretical_seconds is not None else None),
            'frames': frames_requested,
            'samples': frames_requested * frame_samples,
            'seconds_effective': round(pre_roll_sec, 6),
            'frames_effective': frames_effective,
        },
    }
    return pre_roll_sec, pre_roll_audio, plan
