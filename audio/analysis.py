"""Análisis musical objetivo usando librosa.

Métricas comparativas (orientativas, no veredicto perceptual):
- tempo (BPM), chroma, correlación de chroma, onset, tonality (Krumhansl),
  RMS por tramo, ratio de clipping, onset density.

Nota: estas métricas son herramientas comparativas; la validación final es
perceptual (del usuario).
"""
from __future__ import annotations

import logging

import numpy as np
import librosa

logger = logging.getLogger(__name__)

# Umbrales documentados del detector de tempo.
# Señal más corta que esto no permite una estimación de tempo fiable con el
# envelope de onsets (necesita varios pulsos para la autocorrelación).
MIN_TEMPO_DURATION_SEC = 2.0
# RMS por debajo del cual la señal se considera efectivamente en silencio
# (≈ −60 dBFS). No se fuerza una estimación de tempo sobre silencio.
SILENCE_RMS = 1e-3
# Pico de ``onset_strength`` por debajo del cual no hay transitorios con energía
# suficiente para hablar de un pulso identificable (señal constante o casi
# plana). Distingue una señal sin pulsos de una señal musical real.
ONSET_STRENGTH_FLOOR = 1.0

# Claridad mínima del pulso para informar un tempo fiable.
# Es el pico de la autocorrelación normalizada del envelope de onsets dentro del
# rango de tempos plausibles (40–200 BPM). Un metrónomo o una batería sintética
# dan ≈0,7–0,9; el ruido, un único golpe, el rubato o un acorde sostenido dan
# ≈0,0–0,15. No es un porcentaje de confianza: es una propiedad determinista y
# reproducible del envelope de onsets.
TEMPO_CLARITY_FLOOR = 0.3


def mono(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x.mean(axis=1) if x.ndim == 2 else x


def rms_db(x: np.ndarray) -> float:
    r = float(np.sqrt(np.mean(np.square(mono(x)))))
    return 20.0 * np.log10(max(r, 1e-9))


def clip_ratio(x: np.ndarray, threshold: float = 0.999) -> float:
    return float((np.abs(np.asarray(x, dtype=np.float32)) > threshold).mean())


def detect_tempo(x: np.ndarray, sr: int = 48000) -> dict:
    """Detecta el tempo (BPM) distinguiendo los estados posibles.

    Reemplaza la función eliminada ``librosa.beat.tempo`` por la
    API vigente ``librosa.feature.tempo`` y deja de ocultar excepciones. Añade el estado ``uncertain`` para no presentar como tempo
    fiable una señal que produce un número por el mero hecho de tener ataques.

    Devuelve un resultado estructurado:

    - ``status='detected'``: tempo detectado con periodicidad clara, ``bpm`` con
      el valor.
    - ``status='uncertain'``: pulso incierto (ruido, un único golpe, rubato o
      acorde sostenido): hay energía y ataques, pero la periodicidad del envelope
      de onsets es demasiado débil para informar un tempo fiable. ``bpm=None``.
    - ``status='silence'``: señal en silencio (RMS por debajo del umbral).
    - ``status='insufficient'``: señal demasiado corta para estimar el tempo.
    - ``status='no_pulse'``: señal con energía pero sin transitorios
      identificables (constante o casi plana).
    - ``status='error'``: error interno del analizador (no se devuelve 0 de forma
      indiscriminada; la excepción se registra en el log y solo se expone su
      nombre de clase, sin información privada).

    No se inventa un nivel de confianza: la distinción ``detected``/``uncertain``
    se basa en ``TEMPO_CLARITY_FLOOR``, una propiedad determinista del envelope de
    onsets (pico de autocorrelación normalizada), no en un porcentaje.
    """
    y = mono(x)
    duration = len(y) / sr
    if duration < MIN_TEMPO_DURATION_SEC:
        return {'bpm': None, 'status': 'insufficient',
                'detail': (f'señal demasiado corta ({duration:.2f}s < '
                           f'{MIN_TEMPO_DURATION_SEC:.0f}s) para estimar el tempo')}
    rms = float(np.sqrt(np.mean(np.square(y))))
    if rms < SILENCE_RMS:
        return {'bpm': None, 'status': 'silence', 'detail': 'señal en silencio'}

    try:
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    except Exception as exc:  # noqa: BLE001 — el estado de error se distingue
        logger.warning('detector de tempo: onset_strength falló', exc_info=True)
        return {'bpm': None, 'status': 'error', 'detail': type(exc).__name__}

    if float(np.max(onset_env)) < ONSET_STRENGTH_FLOOR:
        return {'bpm': None, 'status': 'no_pulse',
                'detail': 'señal sin pulsos identificables'}

    # No informar un tempo fiable por el mero hecho de producir un
    # número. La claridad del pulso distingue un pulso periódico real de ruido,
    # un golpe único, rubato o un acorde sostenido.
    if _tempo_clarity(onset_env, sr) < TEMPO_CLARITY_FLOOR:
        return {'bpm': None, 'status': 'uncertain',
                'detail': ('pulso incierto: la periodicidad es demasiado débil '
                           'para informar un tempo fiable')}

    try:
        tempo = librosa.feature.tempo(onset_envelope=onset_env, sr=sr)
        bpm = float(np.asarray(tempo).mean())
    except Exception as exc:  # noqa: BLE001 — el estado de error se distingue
        logger.warning('detector de tempo: feature.tempo falló', exc_info=True)
        return {'bpm': None, 'status': 'error', 'detail': type(exc).__name__}

    if not np.isfinite(bpm) or bpm <= 0:
        return {'bpm': None, 'status': 'no_pulse', 'detail': 'sin tempo definible'}
    return {'bpm': bpm, 'status': 'detected'}


def _tempo_clarity(onset_env: np.ndarray, sr: int) -> float:
    """Claridad del pulso: pico de autocorrelación normalizada del envelope.

    Reproducible y determinista (sin aleatoriedad). Devuelve ≈1 para un pulso
    perfectamente periódico y ≈0 para ruido, un único golpe o un envelope sin
    periodicidad. El rango de retardos corresponde a 40–200 BPM con el
    ``hop_length`` por defecto (512 muestras) de ``onset_strength``.
    """
    x = onset_env - np.mean(onset_env)
    if not np.any(x):
        return 0.0
    ac = np.correlate(x, x, mode='full')[len(x) - 1:]
    ac0 = float(ac[0])
    if ac0 <= 0:
        return 0.0
    ac = ac / ac0
    fps = sr / 512.0  # tramas de onset por segundo
    lag_lo = max(1, int(fps * 60.0 / 200.0))
    lag_hi = min(len(ac) - 1, int(fps * 60.0 / 40.0) + 1)
    if lag_lo >= lag_hi or lag_lo >= len(ac):
        return 0.0
    return float(np.max(ac[lag_lo:lag_hi]))


def estimate_tempo(x: np.ndarray, sr: int = 48000) -> float:
    """BPM estimado (float). Devuelve 0.0 si no hay pulso detectable.

    Compatibilidad con los consumidores existentes: delega en
    :func:`detect_tempo` y devuelve solo el número (0.0 para silencio, señal
    insuficiente, ausencia de pulso o error). Para distinguir el estado usa
    :func:`detect_tempo` (expuesto también por ``analyze`` en ``tempo.status``).
    """
    return float(detect_tempo(x, sr)['bpm'] or 0.0)


def chroma(x: np.ndarray, sr: int = 48000) -> np.ndarray:
    return librosa.feature.chroma_stft(y=mono(x), sr=sr)


def chroma_correlation(a: np.ndarray, b: np.ndarray, sr: int = 48000) -> float:
    """Correlación media de chroma por trama (seguimiento armónico)."""
    ca, cb = chroma(a, sr), chroma(b, sr)
    n = min(ca.shape[1], cb.shape[1])
    ca, cb = ca[:, :n], cb[:, :n]
    corrs = []
    for i in range(n):
        if ca[:, i].std() > 1e-6 and cb[:, i].std() > 1e-6:
            corrs.append(float(np.corrcoef(ca[:, i], cb[:, i])[0, 1]))
    return float(np.nanmean(corrs)) if corrs else 0.0


def onset_density(x: np.ndarray, sr: int = 48000) -> float:
    """Onsets por segundo."""
    y = mono(x)
    try:
        frames = librosa.onset.onset_detect(y=y, sr=sr)
        return len(frames) / (len(y) / sr)
    except Exception:
        return 0.0


def tonal_centroid(x: np.ndarray, sr: int = 48000) -> float:
    """Centroide tonal (media circular de clases de altura, en semitonos 0..11)."""
    c = chroma(x, sr)
    weights = c.mean(axis=1)
    weights = weights / (weights.sum() + 1e-9)
    angles = np.arange(12) * (2 * np.pi / 12)
    cx = float(np.sum(weights * np.cos(angles)))
    cy = float(np.sum(weights * np.sin(angles)))
    return (np.arctan2(cy, cx) % (2 * np.pi)) * 12 / (2 * np.pi)


def estimate_key(x: np.ndarray, sr: int = 48000) -> dict:
    """Estimación de tonalidad (Krumhansl-Schmuckler). Devuelve clave, modo y confianza."""
    c = chroma(x, sr)
    profile = c.mean(axis=1)
    profile = profile / (profile.sum() + 1e-9)
    major = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    major = major / major.sum()
    minor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    minor = minor / minor.sum()
    names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
    scores = {}
    for i in range(12):
        maj = float(np.corrcoef(profile, np.roll(major, i))[0, 1])
        minr = float(np.corrcoef(profile, np.roll(minor, i))[0, 1])
        scores[f'{names[i]} mayor'] = maj
        scores[f'{names[i]} menor'] = minr
    best = max(scores, key=scores.get)
    return {'key': best, 'confidence': round(max(scores.values()), 3),
            'top3': sorted(scores, key=scores.get, reverse=True)[:3]}


def _safe(v):
    """Convierte NaN/inf a valores JSON-compatibles (0 para números, None para dict)."""
    import math
    if isinstance(v, dict):
        return {k: _safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_safe(x) for x in v]
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return 0.0
    return v


def analyze(x: np.ndarray, sr: int = 48000) -> dict:
    """Resumen de métricas musicales de una señal (JSON-safe)."""
    key = estimate_key(x, sr)
    # La confianza de clave sobre silencio es 0 (no NaN).
    if key.get('confidence') is None or np.isnan(key.get('confidence', 0.0)):
        key['confidence'] = 0.0
        key['key'] = None
        key['top3'] = []
    # Tempo estructurado con estado distinguido, además del
    # ``bpm`` numérico (compatibilidad con los consumidores existentes).
    tempo = detect_tempo(x, sr)
    return _safe({
        'rms_db': round(rms_db(x), 2),
        'clip_ratio': round(clip_ratio(x), 6),
        'bpm': round(tempo['bpm'] or 0.0, 1),
        'tempo': tempo,
        'onset_density': round(onset_density(x, sr), 3),
        'tonal_centroid': round(tonal_centroid(x, sr), 2),
        'key': key,
    })


def compare(inp: np.ndarray, out: np.ndarray, sr: int = 48000) -> dict:
    """Compara entrada y salida (métricas de fidelidad)."""
    return _safe({
        'chroma_corr': round(chroma_correlation(inp, out, sr), 4),
        'bpm_in': round(estimate_tempo(inp, sr), 1),
        'bpm_out': round(estimate_tempo(out, sr), 1),
        'tempo_diff': round(estimate_tempo(inp, sr) - estimate_tempo(out, sr), 1),
        'onset_in': round(onset_density(inp, sr), 3),
        'onset_out': round(onset_density(out, sr), 3),
    })
