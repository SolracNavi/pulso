"""Bloqueo de archivos entre hilos y procesos (Linux).

Proporciona ``file_lock``, un candado exclusivo que combina:

- Un ``threading.RLock`` por ruta (serializa hilos dentro de un proceso).
- Un bloqueo advisory ``fcntl.flock`` sobre un archivo estable (serializa
  procesos independientes que comparten el almacenamiento).

Se usa para proteger operaciones completas de lectura-modificación-escritura
sobre almacenes compartidos (``project.json``, claves de API, sesiones de
dispositivos) sin depender de la fecha de modificación (que puede no cambiar
entre escrituras cercanas en el tiempo).

El archivo de bloqueo es **independiente** del archivo de datos y nunca se
sustituye: así el bloqueo sigue siendo efectivo aunque el archivo de datos se
reemplace atómicamente (``os.replace`` cambia el inodo, no el archivo de
bloqueo). Usa únicamente la biblioteca estándar de Linux.
"""
from __future__ import annotations

import contextlib
import fcntl
import os
import threading
from pathlib import Path

_REGISTRY = threading.Lock()
_THREAD_LOCKS: dict[str, threading.RLock] = {}


def _thread_lock(key: str) -> threading.RLock:
    with _REGISTRY:
        return _THREAD_LOCKS.setdefault(key, threading.RLock())


@contextlib.contextmanager
def file_lock(lock_path: Path):
    """Bloqueo exclusivo sobre ``lock_path`` (serializa hilos y procesos).

    El archivo de bloqueo se crea (con ``0600``) si no existe y **no** se
    elimina: retirarlo mientras otro proceso lo mantiene abierto rompería la
    exclusión mutua de ``flock``. Al ser un archivo aparte, sustituir el archivo
    de datos no invalida el candado.
    """
    key = os.path.abspath(os.fspath(lock_path))
    tl = _thread_lock(key)
    tl.acquire()
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)
    finally:
        tl.release()
