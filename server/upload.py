"""Límite de subidas y lectura por bloques.

Centraliza la recepción de ``UploadFile`` para evitar cargar archivos completos
en memoria y para rechazar subidas que excedan el volumen máximo permitido:

- ``MAX_UPLOAD_MB`` (por defecto 200, configurable con ``MAGENTA_MAX_UPLOAD_MB``).
- Lectura por bloques y verificación del volumen efectivo recibido.
- Respuesta HTTP ``413`` ante exceso, con limpieza del archivo parcial.
- El archivo se guarda en un temporal que el llamador debe eliminar.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from fastapi import HTTPException, UploadFile

# Bloque de lectura (1 MiB): acota la memoria por petición.
_CHUNK_SIZE = 1024 * 1024

DEFAULT_MAX_UPLOAD_MB = 200


def max_upload_bytes() -> int:
    """Límite efectivo de subida en bytes (leído del entorno en cada llamada)."""
    try:
        mb = int(os.environ.get('MAGENTA_MAX_UPLOAD_MB', str(DEFAULT_MAX_UPLOAD_MB)))
    except ValueError:
        mb = DEFAULT_MAX_UPLOAD_MB
    if mb <= 0:
        mb = DEFAULT_MAX_UPLOAD_MB
    return mb * 1024 * 1024


def save_upload(file: UploadFile, limit_bytes: int | None = None) -> Path:
    """Guarda ``file`` en un temporal ``.wav`` leyendo por bloques.

    Devuelve la ruta al temporal (el llamador lo elimina). Si se supera
    ``limit_bytes`` (o ``max_upload_bytes()`` si es ``None``) lanza ``HTTPException``
    413 y elimina el parcial.
    """
    limit = limit_bytes if limit_bytes is not None else max_upload_bytes()
    fd, name = tempfile.mkstemp(suffix='.wav')
    tmp = Path(name)
    total = 0
    try:
        with os.fdopen(fd, 'wb') as out:
            while True:
                # `UploadFile.file` es el spool síncrono subyacente; leer por
                # bloques evita acumular el archivo completo en memoria.
                chunk = file.file.read(_CHUNK_SIZE)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise HTTPException(status_code=413, detail='subida demasiado grande')
                out.write(chunk)
        return tmp
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
