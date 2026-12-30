"""Escritura segura de archivos sensibles.

Proporciona primitivas compartidas para persistir credenciales y sesiones:

- Directorio privado con permisos restrictivos (``0700``).
- Archivos con permisos ``0600`` desde el momento de su creación.
- Escritura **atómica**: se escribe en un temporal del mismo directorio y se
  sustituye con ``os.replace``. Un lector concurrente ve siempre el archivo
  anterior o el nuevo completos, nunca un archivo truncado o parcial.

No introduce dependencias: usa únicamente la biblioteca estándar.
"""
from __future__ import annotations

import os
from pathlib import Path


def ensure_private_dir(path: Path) -> None:
    """Crea el directorio (si falta) y aplica permisos ``0700``.

    Los permisos restrictivos se aplican **solo** cuando el directorio se crea
    aquí: un directorio preexistente (p. ej. un override de ruta hacia un
    directorio compartido por el propietario) no se modifica, para no alterar
    permisos de recursos ajenos a la aplicación.
    """
    existed = path.is_dir()
    path.mkdir(parents=True, exist_ok=True)
    if not existed:
        try:
            os.chmod(path, 0o700)
        except OSError:
            pass


def atomic_write_text(path: Path, text: str) -> None:
    """Escribe ``text`` en ``path`` de forma atómica y con permisos ``0600``.

    El directorio contenedor se crea con ``0700``. El archivo nace con ``0600``
    (sin la ventana de permisos laxos de ``write_text`` + ``chmod``) y, si ya
    existía, se reaplica ``0600`` al sustituirlo.
    """
    ensure_private_dir(path.parent)
    tmp = path.with_name(path.name + '.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        with os.fdopen(fd, 'w') as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
