"""Verificación de integridad de los recursos del modelo.

Comprueba, antes de activar un recurso como válido:

- Tamaño esperado (bytes).
- SHA-256 del contenido.
- Integridad estructural del formato (cabecera safetensors, magia TFLite).

La inspección de archivos es **segura**: solo se leen bytes y se parsea la
cabecera JSON de safetensors (nunca se deserializa ni ejecuta código arbitrario;
no se habilita ``trust_remote_code``).

Estados por recurso:

- ``missing``      — no hay archivo ni descarga parcial.
- ``incomplete``   — existe ``.part`` o el archivo es más corto que lo esperado.
- ``installed``    — presente y con el tamaño correcto (hash aún no verificado).
- ``verified``     — presente, tamaño + SHA-256 + formato correctos.
- ``corrupt``      — presente, tamaño correcto pero hash/formato incorrectos.
- ``incompatible`` — presente con un tamaño distinto (otra versión/revisión).
"""
from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

MISSING = "missing"
INCOMPLETE = "incomplete"
INSTALLED = "installed"
VERIFIED = "verified"
CORRUPT = "corrupt"
INCOMPATIBLE = "incompatible"

# Límite defensivo de la cabecera JSON de safetensors (suficiente para MRT3).
_MAX_SAFETENSORS_HEADER = 64 * 1024 * 1024

_TFLITE_MAGIC = b"TFL3"


def sha256_of_file(path: str | Path, chunk_bytes: int = 1 << 20) -> str:
    """Calcula el SHA-256 de un archivo en streaming (sin cargarlo en memoria)."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_bytes)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def file_size(path: str | Path) -> int:
    return Path(path).stat().st_size


def partial_path(path: str | Path) -> Path:
    p = Path(path)
    return p.with_name(p.name + ".part")


def check_format(path: str | Path, fmt: str) -> tuple[bool, str]:
    """Comprueba la integridad estructural del formato. Devuelve (ok, detalle).

    Para ``sentencepiece`` no hay magia portable con la biblioteca estándar; la
    integridad descansa en el SHA-256 (el hash determina completamente el
    contenido).
    """
    if fmt == "safetensors":
        return _check_safetensors(path)
    if fmt == "tflite":
        return _check_tflite(path)
    if fmt == "sentencepiece":
        return True, "ok (integridad por SHA-256)"
    return True, "ok (sin verificación estructural para este formato)"


def _check_safetensors(path: str | Path) -> tuple[bool, str]:
    try:
        with open(path, "rb") as fh:
            head = fh.read(8)
        if len(head) < 8:
            return False, "cabecera safetensors incompleta (< 8 bytes)"
        (nbytes,) = struct.unpack("<Q", head)
        if nbytes > _MAX_SAFETENSORS_HEADER:
            return False, f"cabecera safetensors sospechosamente grande ({nbytes})"
        with open(path, "rb") as fh:
            fh.seek(8)
            header = fh.read(nbytes)
        if len(header) < nbytes:
            return False, "cabecera safetensors truncada"
        json.loads(header.decode("utf-8"))
        return True, "ok"
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, struct.error) as exc:
        return False, f"cabecera safetensors inválida: {exc}"


def _check_tflite(path: str | Path) -> tuple[bool, str]:
    # Un archivo TFLite es un FlatBuffer: los primeros 4 bytes son el offset a
    # la tabla raíz (u32) y los bytes 4..8 contienen el identificador "TFL3".
    try:
        with open(path, "rb") as fh:
            head = fh.read(8)
    except OSError as exc:
        return False, f"no legible: {exc}"
    if len(head) >= 8 and head[4:8] == _TFLITE_MAGIC:
        return True, "ok"
    return False, f"magia TFLite inválida: {head[4:8]!r}"


def resource_status(resource, path: str | Path, full: bool = False) -> dict:
    """Estado de un recurso en una ruta local.

    Args:
        resource: instancia de ``manifest.Resource``.
        path: ruta absoluta del archivo.
        full: si es True, verifica SHA-256 y formato; si es False, solo tamaño
            (rápido, para ``list``/``plan``).

    Un **archivo final válido tiene prioridad sobre cualquier parcial residual**
    (``.part``): la existencia de un ``.part`` no oculta un archivo íntegro ya
    presente, y la activación final exige siempre la verificación SHA-256.
    """
    p = Path(path)
    part = partial_path(p)

    # 1. Evaluar primero el archivo final.
    if p.exists():
        try:
            actual_size = file_size(p)
        except OSError as exc:
            return {"status": MISSING, "reason": f"no legible: {exc}", "size": 0}

        expected = resource.size_bytes
        if actual_size < expected:
            # Truncado; si además hay un parcial, es reanudable.
            if part.exists():
                return {"status": INCOMPLETE,
                        "reason": "archivo truncado con descarga parcial presente",
                        "size": actual_size}
            return {"status": INCOMPLETE, "reason": "archivo truncado",
                    "size": actual_size}
        if actual_size > expected:
            return {"status": INCOMPATIBLE,
                    "reason": f"tamaño distinto al esperado ({actual_size} > {expected})",
                    "size": actual_size}
        if not full:
            # Tamaño correcto (el .part residual no demuestra incompletitud).
            return {"status": INSTALLED, "reason": "tamaño correcto (hash sin verificar)",
                    "size": actual_size}

        # Verificación completa (hash + formato).
        try:
            actual_hash = sha256_of_file(p)
        except OSError as exc:
            return {"status": CORRUPT, "reason": f"no legible para hash: {exc}",
                    "size": actual_size}
        if actual_hash != resource.sha256:
            return {"status": CORRUPT,
                    "reason": "SHA-256 no coincide con el esperado",
                    "size": actual_size, "sha256": actual_hash}
        ok, fmt_detail = check_format(p, resource.format)
        if not ok:
            return {"status": CORRUPT, "reason": f"formato inválido: {fmt_detail}",
                    "size": actual_size, "sha256": actual_hash}
        # Íntegro: el .part residual (si lo hubiera) es irrelevante.
        return {"status": VERIFIED, "reason": "tamaño + SHA-256 + formato correctos",
                "size": actual_size, "sha256": actual_hash}

    # 2. Sin archivo final: el parcial describe una descarga incompleta.
    if part.exists():
        return {"status": INCOMPLETE, "reason": "descarga parcial presente (.part)",
                "size": _size_or(part, 0)}

    return {"status": MISSING, "reason": "archivo no presente", "size": 0}


def _size_or(path: Path, default: int) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return default


def verify_resource(resource, path: str | Path) -> dict:
    """Verificación completa (alias con ``full=True``)."""
    return resource_status(resource, path, full=True)
