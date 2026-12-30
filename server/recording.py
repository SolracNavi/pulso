"""Grabación de sesiones (Etapa F): instrumento, acompañamiento y mezcla.

Guarda tres WAV (instrumento, acompañamiento, mezcla) y un JSON de metadatos.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from inference.alignment import alignment_metadata
from inference.engine import SAMPLE_RATE
from server.paths import recordings_dir

# Raíz de grabaciones (override: MAGENTA_RECORDINGS_DIR). Se resuelve al importar
# este módulo; en pruebas, `tests/conftest.py` configura la variable antes.
RECORDINGS_DIR = recordings_dir()

# Nombre de una grabación legítima. Las grabaciones se llaman
# ``YYYYMMDD_HHMMSS`` (con sufijo ``_N`` opcional para dos finalizaciones en el
# mismo segundo). Cualquier otro directorio de primer nivel (projects,
# versions, api_v1, demo, demos, demos_corregidas, ...) no es una grabación.
_RECORDING_NAME_RE = re.compile(r'^\d{8}_\d{6}(?:_\d+)?$')


def _is_recording_dir(d: Path) -> bool:
    return d.is_dir() and _RECORDING_NAME_RE.match(d.name) is not None


def _reserve_recording_dir(base: Path, ts: str) -> Path:
    """Reserva un directorio de grabación único de forma atómica.

    ``Path.mkdir(exist_ok=False)`` es la primitiva atómica: dos finalizaciones en
    el mismo segundo (o desde procesos distintos) no pueden reclamar el mismo
    directorio. El primero conserva el nombre histórico ``YYYYMMDD_HHMMSS``; los
    siguientes reciben sufijo ``_2``, ``_3``, ... sin sobrescribir nunca.
    """
    for i in range(10000):
        name = ts if i == 0 else f'{ts}_{i + 1}'
        d = base / name
        try:
            d.mkdir(parents=True, exist_ok=False)
            return d
        except FileExistsError:
            continue
    raise RuntimeError('no se pudo reservar un directorio único de grabación')


def record_session(
    input_audio: np.ndarray,
    output_audio: np.ndarray,
    metadata: dict,
    fmt: str = 'wav',
) -> Path:
    """Guarda una sesión y devuelve el directorio creado.

    fmt: 'wav' (PCM_16 sin pérdida) o 'flac' (compresión sin pérdida).
    """
    ts = time.strftime('%Y%m%d_%H%M%S')
    d = _reserve_recording_dir(RECORDINGS_DIR, ts)

    ext = 'flac' if fmt == 'flac' else 'wav'
    subtype = 'PCM_16' if fmt == 'wav' else None
    sf.write(str(d / f'instrumento.{ext}'), input_audio, SAMPLE_RATE, subtype=subtype, format=fmt.upper())
    sf.write(str(d / f'acompanamiento.{ext}'), output_audio, SAMPLE_RATE, subtype=subtype, format=fmt.upper())

    # Mezcla (alinear longitudes).
    n = max(input_audio.shape[0], output_audio.shape[0])
    mix = np.zeros((n, 2), dtype=np.float32)
    mix[:input_audio.shape[0]] += input_audio.astype(np.float32)
    mix[:output_audio.shape[0]] += output_audio.astype(np.float32)
    mix = np.clip(mix, -1, 1)
    sf.write(str(d / f'mezcla.{ext}'), mix, SAMPLE_RATE, subtype=subtype, format=fmt.upper())

    metadata = dict(metadata)
    metadata['fecha'] = ts
    metadata['sample_rate'] = SAMPLE_RATE
    metadata['format'] = fmt
    # El acompañamiento guardado ya está compensado temporalmente.
    metadata['alignment'] = alignment_metadata()
    (d / 'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False))
    return d


def list_recordings() -> list[dict]:
    """Lista las grabaciones disponibles con sus metadatos.

    Solo se listan directorios con nombre de grabación
    (``YYYYMMDD_HHMMSS``), excluyendo ``projects`` y las carpetas internas sin
    ocultar grabaciones legítimas.
    """
    if not RECORDINGS_DIR.exists():
        return []
    out = []
    for d in sorted(RECORDINGS_DIR.iterdir(), reverse=True):
        if not _is_recording_dir(d):
            continue
        meta = {}
        mf = d / 'metadata.json'
        if mf.exists():
            try:
                meta = json.loads(mf.read_text())
            except Exception:
                pass
        files = sorted(p.name for p in d.iterdir() if p.is_file())
        out.append({'dir': d.name, 'metadata': meta, 'files': files})
    return out
