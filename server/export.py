"""Exportación para producción musical.

Permite exportar grabaciones/demos en WAV (16/24/32-float) o FLAC, a 44.1 o
48 kHz, y descargar todas las pistas de un directorio en ZIP, manteniendo las
pistas alineadas desde el mismo origen temporal.



- Las categorías exportables están en una lista explícita (``EXPORT_CATEGORIES``)
  y se resuelven contra un directorio autorizado fijo, nunca a partir de
  parámetros arbitrarios del cliente.
- Los nombres se validan (sin separadores ni ``..``) y las rutas se confinan con
  ``resolve()``, rechazando enlaces simbólicos.
- Las conversiones se escriben en un directorio temporal independiente
  (``tempfile.mkdtemp``), nunca en el directorio de origen, y se limpian siempre.
"""
from __future__ import annotations

import logging
import shutil
import tempfile
import zipfile
from pathlib import Path

import soundfile as sf

from inference.engine import SAMPLE_RATE
from server.paths import recordings_dir

logger = logging.getLogger(__name__)

SUPPORTED_FMT = {'wav': {'PCM_16': 'WAV', 'PCM_24': 'WAV', 'FLOAT': 'WAV'},
                 'flac': {'PCM_16': 'FLAC', 'PCM_24': 'FLAC'}}

# Categorías autorizadas -> subdirectorio dentro de recordings_dir().
# Asociación explícita (aunque hoy es 1:1) para no construir orígenes arbitrarios.
EXPORT_CATEGORIES = {
    'demos': 'demos',
    'demos_corregidas': 'demos_corregidas',
    'versions': 'versions',
}

_AUDIO_SUFFIXES = ('.wav', '.flac')


def convert(in_path: Path, out_path: Path, fmt: str = 'wav',
            bit_depth: str = 'PCM_16', sample_rate: int = SAMPLE_RATE) -> None:
    """Convierte un WAV a otro formato/bit depth/sample rate."""
    data, sr = sf.read(str(in_path), dtype='float32', always_2d=True)
    if sr != sample_rate:
        import resampy
        data = resampy.resample(data.T, sr, sample_rate, axis=-1).T
    subtype = bit_depth if fmt == 'wav' else (bit_depth if bit_depth != 'FLOAT' else 'PCM_16')
    sf.write(str(out_path), data, sample_rate, format=fmt.upper(), subtype=subtype)


def resolve_export_dir(kind: str, name: str) -> Path | None:
    """Resuelve el directorio autorizado de una exportación, o ``None``.

    Valida ``kind`` contra la lista blanca, ``name`` como componente simple
    (sin separadores ni ``..``) y confina la ruta resuelta al subdirectorio
    autorizado, rechazando enlaces simbólicos.
    """
    if kind not in EXPORT_CATEGORIES:
        return None
    if (not isinstance(name, str) or not name
            or name in ('.', '..') or '/' in name or '\\' in name):
        return None
    base = recordings_dir() / EXPORT_CATEGORIES[kind]
    try:
        base_resolved = base.resolve()
    except (OSError, RuntimeError):
        return None
    candidate = base / name
    if candidate.is_symlink():
        return None
    try:
        resolved = candidate.resolve()
    except (OSError, RuntimeError):
        return None
    if resolved.parent != base_resolved or not resolved.is_dir():
        return None
    return resolved


def _unique_arcname(base: str, used: set[str]) -> str:
    """Devuelve ``base`` o un nombre con sufijo numérico si ya fue usado."""
    if base not in used:
        used.add(base)
        return base
    p = Path(base)
    stem, suffix = p.stem, p.suffix
    i = 2
    while f'{stem}_{i}{suffix}' in used:
        i += 1
    name = f'{stem}_{i}{suffix}'
    used.add(name)
    return name


def build_export_zip(src_dir: Path, fmt: str = 'wav', bit_depth: str = 'PCM_16',
                     sample_rate: int = SAMPLE_RATE) -> tuple[Path, Path, int]:
    """Construye un ZIP de exportación en un archivo temporal.

    Devuelve ``(zip_path, tmpdir, count)`` donde ``count`` es el número de
    entradas incluidas. El llamador debe eliminar ``tmpdir`` (tras servir el
    ZIP). Ante cualquier error, limpia el temporal y relanza la excepción.
    """
    src_dir = Path(src_dir)
    tmpdir = Path(tempfile.mkdtemp(prefix='magenta-export-'))
    zip_path = tmpdir / 'export.zip'
    used: set[str] = set()
    count = 0
    try:
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as z:
            for i, p in enumerate(sorted(src_dir.iterdir())):
                # Solo archivos regulares, sin seguir enlaces simbólicos.
                if p.is_symlink() or not p.is_file():
                    continue
                if p.suffix.lower() in _AUDIO_SUFFIXES:
                    ext = 'flac' if fmt == 'flac' else 'wav'
                    arcname = _unique_arcname(p.stem + '.' + ext, used)
                    converted = tmpdir / f'_conv_{i}.{ext}'
                    try:
                        convert(p, converted, fmt, bit_depth, sample_rate)
                        z.write(converted, arcname)
                    finally:
                        converted.unlink(missing_ok=True)
                    count += 1
                elif p.name == 'metadata.json':
                    arcname = _unique_arcname('metadata.json', used)
                    z.write(p, arcname)
                    count += 1
        return zip_path, tmpdir, count
    except Exception:
        logger.exception('Error generando exportación ZIP')
        shutil.rmtree(tmpdir, ignore_errors=True)
        raise


def list_exportable() -> list[dict]:
    """Lista directorios exportables (demos, versiones, grabaciones)."""
    out = []
    for kind, sub in EXPORT_CATEGORIES.items():
        root = recordings_dir() / sub
        if not root.exists():
            continue
        try:
            entries = sorted(root.iterdir())
        except OSError:
            continue
        for d in entries:
            if d.is_dir() and not d.is_symlink():
                out.append({'kind': kind, 'name': d.name,
                            'files': sorted(p.name for p in d.iterdir())})
    return out
