"""Importar/cargar no debe escribir en el almacén de credenciales.

Estas pruebas usan **procesos Python independientes** con ``HOME``, ``XDG_*`` y
``TMPDIR`` temporales, credenciales sintéticas y centinelas, para demostrar que
la carga del almacén de claves de API está libre de efectos secundarios:

- Importar ``server.api_keys`` no crea ni modifica archivos.
- Leer un almacén existente no lo reescribe (contenido y ``mtime`` intactos).
- La ausencia del almacén no provoca su creación durante la importación.
- Un archivo con formato inválido no se reemplaza silenciosamente.
- Importar ``server.app`` no provoca escrituras de credenciales.
- La persistencia ocurre únicamente en operaciones explícitas.

Todo es sintético: ningún test lee o escribe credenciales reales.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _build_env(tmp: Path) -> dict:
    """Entorno limpio y aislado para un subproceso que importa la aplicación."""
    env = {
        'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
        'HOME': str(tmp / 'home'),
        'XDG_CONFIG_HOME': str(tmp / 'xdg-config'),
        'XDG_STATE_HOME': str(tmp / 'xdg-state'),
        'TMPDIR': str(tmp / 'tmp'),
        'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONUNBUFFERED': '1',
        'JAX_PLATFORMS': 'cpu',
        'MAGENTA_AUTH_TOKEN': 'token-sintetico-b4',
        'MAGENTA_API_KEYS': 'mg_b4_sintetica',
        'MAGENTA_API_KEYS_PATH': str(tmp / 'creds' / 'api_keys.json'),
        'MAGENTA_AUTH_TOKEN_PATH': str(tmp / 'creds' / 'auth_token'),
        'MAGENTA_RECORDINGS_DIR': str(tmp / 'recordings'),
        'MAGENTA_CONFIG_DIR': str(tmp / 'configs'),
    }
    for d in ('home', 'xdg-config', 'xdg-state', 'tmp', 'creds', 'recordings', 'configs'):
        (tmp / d).mkdir(parents=True, exist_ok=True)
    return env


def _run(code: str, env: dict) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, '-c', code], cwd=str(REPO), env=env,
        capture_output=True, text=True, timeout=120)


def test_import_does_not_create_missing_store(tmp_path):
    """Importar ``server.api_keys`` con almacén ausente no crea el archivo."""
    env = _build_env(tmp_path)
    store = Path(env['MAGENTA_API_KEYS_PATH'])
    assert not store.exists()
    r = _run('import server.api_keys; print(server.api_keys.api_keys.path)', env)
    assert r.returncode == 0, r.stderr
    assert not store.exists(), 'la importación creó un almacén ausente'
    # El directorio tampoco debe crearse por la mera importación.
    assert not store.parent.exists() or not any(store.parent.iterdir())


def test_import_does_not_modify_existing_store(tmp_path):
    """Importar ``server.api_keys`` no modifica un almacén existente (centinela)."""
    env = _build_env(tmp_path)
    store = Path(env['MAGENTA_API_KEYS_PATH'])
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(json.dumps({'keys': {'mg_centinela': {'client_id': 'c1',
                                                           'active': True}}}) + '\n')
    store.chmod(0o600)
    before_hash = _sha256(store)
    before_mtime = store.stat().st_mtime_ns
    before_mode = store.stat().st_mode & 0o777

    r = _run('import server.api_keys', env)
    assert r.returncode == 0, r.stderr

    assert _sha256(store) == before_hash, 'el almacén fue reescrito'
    assert store.stat().st_mtime_ns == before_mtime, 'el mtime cambió'
    assert (store.stat().st_mode & 0o777) == before_mode, 'los permisos cambiaron'


def test_reading_existing_store_does_not_rewrite(tmp_path):
    """Instanciar el almacén y leerlo no reescribe el archivo (mtime intacto)."""
    env = _build_env(tmp_path)
    store = Path(env['MAGENTA_API_KEYS_PATH'])
    store.parent.mkdir(parents=True, exist_ok=True)
    import hashlib as _hl
    digest = _hl.sha256(b'mg_a').hexdigest()
    store.write_text(json.dumps({
        'format': 2, 'algorithm': 'sha256',
        'keys': {digest: {'key_id': 'k_1', 'client_id': 'c1', 'label': 'l',
                          'role': 'client', 'active': True, 'created': '', 'revoked': None}},
    }) + '\n')
    store.chmod(0o600)
    before_hash = _sha256(store)
    before_mtime = store.stat().st_mtime_ns

    code = (
        'from server.api_keys import ApiKeyStore\n'
        's = ApiKeyStore()\n'
        'assert s.verify("mg_a") is not None\n'
        'assert s.load_error is None\n'
        'print(s.list())\n'
    )
    r = _run(code, env)
    assert r.returncode == 0, r.stderr
    assert _sha256(store) == before_hash
    assert store.stat().st_mtime_ns == before_mtime


def test_invalid_format_not_replaced(tmp_path):
    """Un almacén con formato inválido no se reemplaza por uno vacío."""
    env = _build_env(tmp_path)
    store = Path(env['MAGENTA_API_KEYS_PATH'])
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text('{"keys": {ESTE JSON ES INVALIDO\n')
    before_hash = _sha256(store)
    before_mtime = store.stat().st_mtime_ns

    code = (
        'from server.api_keys import ApiKeyStore\n'
        's = ApiKeyStore()\n'
        'print("load_error" if s.load_error else "no_error")\n'
        'print(s.verify("mg_centinela"))\n'
    )
    r = _run(code, env)
    assert r.returncode == 0, r.stderr
    assert 'load_error' in r.stdout
    # El archivo corrupto queda intacto.
    assert _sha256(store) == before_hash, 'el archivo inválido fue reemplazado'
    assert store.stat().st_mtime_ns == before_mtime


def test_explicit_create_persists_and_invalid_refuses(tmp_path):
    """La persistencia ocurre solo en operaciones explícitas; sobre un archivo
    corrupto, la escritura explícita se rechaza en lugar de destruirlo."""
    env = _build_env(tmp_path)
    store = Path(env['MAGENTA_API_KEYS_PATH'])

    # 1) Crear una clave nueva es una operación explícita: sí persiste.
    code = (
        'from server.api_keys import ApiKeyStore\n'
        's = ApiKeyStore()\n'
        'out = s.create("sintetica-explicita")\n'
        'print(out["key"].startswith("mg_"))\n'
    )
    r = _run(code, env)
    assert r.returncode == 0, r.stderr
    assert store.exists(), 'la operación explícita no persistió'

    # 2) Sobre un almacén corrupto, la escritura explícita no lo destruye.
    store.write_text('NO ES JSON\n')
    before_hash = _sha256(store)
    code2 = (
        'from server.api_keys import ApiKeyStore\n'
        's = ApiKeyStore()\n'
        'try:\n'
        '    s.create("x")\n'
        '    print("creada")\n'
        'except RuntimeError:\n'
        '    print("rechazada")\n'
    )
    r2 = _run(code2, env)
    assert r2.returncode == 0, r2.stderr
    assert 'rechazada' in r2.stdout
    assert _sha256(store) == before_hash, 'el archivo corrupto fue destruido'


def test_import_server_app_does_not_write_credentials(tmp_path):
    """Importar ``server.app`` no escribe en los archivos de credenciales."""
    env = _build_env(tmp_path)
    keys = Path(env['MAGENTA_API_KEYS_PATH'])
    token = Path(env['MAGENTA_AUTH_TOKEN_PATH'])
    # Sembrar centinelas sintéticos con permisos 0600.
    keys.parent.mkdir(parents=True, exist_ok=True)
    keys.write_text(json.dumps({'keys': {}}) + '\n')
    keys.chmod(0o600)
    token.write_text('token-centinela\n')
    token.chmod(0o600)
    keys_hash, keys_mtime = _sha256(keys), keys.stat().st_mtime_ns
    token_hash, token_mtime = _sha256(token), token.stat().st_mtime_ns

    r = _run('import server.app', env)
    assert r.returncode == 0, r.stderr

    assert _sha256(keys) == keys_hash, 'import server.app reescribió el almacén de claves'
    assert keys.stat().st_mtime_ns == keys_mtime
    assert _sha256(token) == token_hash, 'import server.app reescribió el archivo de token'
    assert token.stat().st_mtime_ns == token_mtime
