"""Bloqueo por recurso (``fcntl.flock``) para evitar descargas concurrentes.

Un lock por archivo (no global) evita que dos procesos descarguen el mismo
recurso al mismo destino sin bloquear operaciones de lectura independientes.
Los locks se liberan automáticamente al cerrar el descriptor (incluido si el
proceso muere o es interrumpido). No se bloquean las lecturas puras.
"""
from __future__ import annotations

import contextlib
import errno
import fcntl
import os
import time
from pathlib import Path

from . import verify


def lock_path_for(dest: str | Path) -> Path:
    p = Path(dest)
    return p.with_name(p.name + ".lock")


@contextlib.contextmanager
def resource_lock(dest: str | Path, timeout: float | None = None):
    """Adquiere un lock exclusivo sobre ``<dest>.lock``.

    Args:
        dest: ruta del archivo destino del recurso.
        timeout: segundos de espera; ``None`` espera indefinidamente. Si expira,
            lanza ``TimeoutError`` sin dejar el lock adquirido.
    """
    lock_path = lock_path_for(dest)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN):
                    raise
                if deadline is not None and time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"no se pudo adquirir el lock de {dest} en {timeout}s"
                    ) from exc
                time.sleep(0.1)
        try:
            yield lock_path
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
    finally:
        os.close(fd)


def cleanup_partial(dest: str | Path) -> None:
    """Elimina el archivo ``.part`` asociado (no toca el destino final)."""
    verify.partial_path(dest).unlink(missing_ok=True)
