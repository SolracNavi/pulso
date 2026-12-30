"""Robustez adicional del almacenamiento.

Verifica con almacenes sintéticos:

- Validación explícita de tipos y estructuras (sin ``AttributeError`` ante
  ``[]``, ``null`` o tablas malformadas).
- Permisos de directorios preexistentes ajenos a la aplicación: no se modifican.
- Permisos restrictivos en los recursos propios (creados por la aplicación).
- Objetos sensibles (``TransportCredentials``) sin secretos en ``repr``.
"""
from __future__ import annotations

from pathlib import Path

from server.device_sessions import DeviceSessionStore
from server.secure_storage import ensure_private_dir
from transport.credentials import TransportCredentials


def test_ensure_private_dir_preserves_preexisting(tmp_path):
    d = tmp_path / 'preexistente'
    d.mkdir()
    d.chmod(0o755)
    ensure_private_dir(d)
    assert (d.stat().st_mode & 0o777) == 0o755, 'modificó un directorio ajeno'

    d2 = tmp_path / 'nuevo'
    ensure_private_dir(d2)
    assert (d2.stat().st_mode & 0o777) == 0o700, 'no restringe su propio directorio'


def test_transport_credentials_repr_hides_session_key():
    key = b'k' * 32
    creds = TransportCredentials(stream_id=123, session_key=key)
    r = repr(creds)
    assert key.hex() not in r
    assert 'session_key' not in r
    assert '123' in r  # el identificador (no secreto) sí es visible


def test_device_sessions_invalid_structures_rejected(tmp_path):
    cases = ['[]', 'null', '"texto"',
             '{"format": 1, "algorithm": "sha256", "sessions": []}',
             '{"format": 1, "algorithm": "sha256", "sessions": [{"x": 1}]}']
    for i, raw in enumerate(cases):
        p = tmp_path / f's{i}.json'
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(raw)
        s = DeviceSessionStore(p)
        assert s.load_error is not None, f'caso no rechazado: {raw}'
        assert s.verify('token-sintetico') is None
        assert p.read_text() == raw, 'el archivo inválido fue modificado'
