"""Almacenamiento protegido de credenciales.

Verifica que el almacén de claves de API:

- Viva fuera del árbol del repositorio (XDG), con directorio ``0700`` y archivo
  ``0600``.
- Persista únicamente el resumen criptográfico (nunca la clave completa).
- Escriba de forma atómica (el archivo nunca queda truncado/parcial).
- No exponga claves completas ni resúmenes en los listados.
- Permita revocar por ``key_id`` o por la clave completa.
- No migre ni modifique automáticamente almacenes heredados (formato 1).

Todo es sintético: ningún test toca credenciales reales.
"""
from __future__ import annotations

import hashlib
import json
import stat

import pytest

from server import paths
from server.api_keys import ApiKeyStore, _digest
from server.secure_storage import atomic_write_text


def _mode(p) -> int:
    return p.stat().st_mode & 0o777


def test_store_path_resolves_outside_repo(tmp_path, monkeypatch):
    monkeypatch.delenv('MAGENTA_API_KEYS_PATH', raising=False)
    monkeypatch.delenv('MAGENTA_CREDENTIALS_DIR', raising=False)
    monkeypatch.delenv('MAGENTA_STATE_DIR', raising=False)
    monkeypatch.delenv('XDG_STATE_HOME', raising=False)
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))
    p = paths.api_keys_path()
    assert paths.ROOT not in p.parents
    assert p == home / '.local' / 'state' / 'magenta-linux' / 'credentials' / 'api_keys.json'


def test_create_persists_hashed_with_restrictive_permissions(tmp_path):
    store = ApiKeyStore(tmp_path / 'creds' / 'keys.json')
    created = store.create('sintetica')
    p = store.path

    assert p.exists()
    assert _mode(p) == 0o600
    assert _mode(p.parent) == 0o700

    raw = p.read_text()
    # Nunca se persiste la clave completa.
    assert created['key'] not in raw
    # Se persiste el resumen criptográfico.
    assert _digest(created['key']) in raw
    data = json.loads(raw)
    assert data['format'] == 2 and data['algorithm'] == 'sha256'


def test_verify_hashed_key_and_no_secret_in_result(tmp_path):
    store = ApiKeyStore(tmp_path / 'keys.json')
    created = store.create('sintetica')
    entry = store.verify(created['key'])
    assert entry is not None
    assert entry['client_id'] == created['client_id']
    assert entry['key_id'] == created['key_id']
    # verify no devuelve la clave completa.
    assert 'key' not in entry
    assert store.verify('mg_inexistente') is None
    assert store.verify(None) is None


def test_list_never_exposes_secrets_or_digests(tmp_path, monkeypatch):
    monkeypatch.setenv('MAGENTA_API_KEYS', '')
    monkeypatch.setenv('MAGENTA_ADMIN_API_KEY', '')
    store = ApiKeyStore(tmp_path / 'keys.json')
    created = store.create('sintetica')
    listed = store.list()
    assert len(listed) == 1
    row = listed[0]
    assert row['key_id'] == created['key_id']
    assert created['key'] not in json.dumps(listed)
    assert _digest(created['key']) not in json.dumps(listed)
    assert set(row) == {'key_id', 'client_id', 'label', 'role', 'active', 'created'}


def test_revoke_by_key_and_by_key_id(tmp_path):
    store = ApiKeyStore(tmp_path / 'keys.json')
    a = store.create('a')
    b = store.create('b')

    assert store.revoke(a['key']) is True
    assert store.verify(a['key']) is None
    assert store.verify(b['key']) is not None

    assert store.revoke(b['key_id']) is True
    assert store.verify(b['key']) is None


def test_atomic_write_never_leaves_partial(tmp_path):
    """La escritura atómica sustituye el archivo completo (sin estado parcial)."""
    p = tmp_path / 'creds' / 'keys.json'
    atomic_write_text(p, '{"format": 2, "algorithm": "sha256", "keys": {}}')
    assert p.read_text().startswith('{')
    assert _mode(p) == 0o600
    assert _mode(p.parent) == 0o700
    # No queda ningún temporal residual.
    assert sorted(x.name for x in p.parent.iterdir()) == ['keys.json']


def test_legacy_store_not_migrated_or_rewritten(tmp_path):
    """Un almacén heredado (formato 1, claves en texto plano) no se usa ni se
    reescribe automáticamente."""
    p = tmp_path / 'legacy' / 'keys.json'
    p.parent.mkdir(parents=True)
    p.write_text(json.dumps({'keys': {'mg_legacy': {'client_id': 'c1',
                                                    'label': 'x',
                                                    'active': True,
                                                    'created': ''}}}))
    p.chmod(0o600)
    before = p.read_text()
    before_mtime = p.stat().st_mtime_ns

    store = ApiKeyStore(p)
    assert store.load_error is not None
    assert store.verify('mg_legacy') is None  # no se reutiliza la clave heredada
    assert p.read_text() == before  # no se reescribió
    assert p.stat().st_mtime_ns == before_mtime
    # Escribir sobre un almacén no reconocido se rechaza (no lo destruye).
    with pytest.raises(RuntimeError):
        store.create('nueva')
    assert p.read_text() == before


def test_corrupt_json_not_replaced(tmp_path):
    p = tmp_path / 'corrupt' / 'keys.json'
    p.parent.mkdir(parents=True)
    p.write_text('{no es json')
    before = p.read_text()

    store = ApiKeyStore(p)
    assert store.load_error is not None
    assert store.verify('mg_x') is None
    assert p.read_text() == before


def test_env_seeding_is_in_memory_only(tmp_path, monkeypatch):
    """Las claves de ``MAGENTA_API_KEYS`` se siembran en memoria, sin persistir."""
    monkeypatch.setenv('MAGENTA_API_KEYS', 'mg_env_sintetica')
    monkeypatch.setenv('MAGENTA_ADMIN_API_KEY', 'mg_admin_sintetica')
    p = tmp_path / 'env' / 'keys.json'
    store = ApiKeyStore(p)

    assert store.verify('mg_env_sintetica') is not None
    admin = store.verify('mg_admin_sintetica')
    assert admin is not None and admin['role'] == 'admin'
    # No se creó ningún archivo por sembrar desde el entorno.
    assert not p.exists()
