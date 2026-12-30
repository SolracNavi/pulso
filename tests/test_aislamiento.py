"""Pruebas de regresión del aislamiento de tests.

Demuestran que la ejecución de la suite no toca los datos reales del usuario:
el almacén de claves, las grabaciones y las configuraciones se redirigen a un
directorio temporal; los sockets se liberan; y una ejecución no hereda estado
de la anterior. No se usan credenciales ni grabaciones reales como datos de
prueba: todo es sintético.
"""
from __future__ import annotations

import hashlib
import os
import socket
import subprocess
import sys
from pathlib import Path

import numpy as np

from server import paths
from server import recording
from server.api_keys import ApiKeyStore, api_keys


def test_api_store_uses_temp_location():
    """El almacén de claves global apunta al temporal configurado, no al repo."""
    configured = Path(os.environ['MAGENTA_API_KEYS_PATH'])
    assert api_keys.path == configured
    # No vive dentro del repositorio (no es configs/api_keys.json real).
    assert paths.ROOT not in api_keys.path.parents
    assert api_keys.path != paths.ROOT / 'configs' / 'api_keys.json'


def test_real_api_keys_file_untouched_by_create(tmp_path, monkeypatch):
    """Crear una clave sintética no modifica el almacén real de claves.

    El almacén "real" se representa con un centinela sintético creado en
    ``tmp_path`` (apuntando ``server.paths.ROOT`` a ese directorio con
    ``monkeypatch``), de modo que la prueba no dependa del archivo real e
    ignorado por Git ``configs/api_keys.json`` ni lo lea. Si la creación de la
    clave escribiera en la ubicación "real", el hash del centinela cambiaría y
    la prueba fallaría.
    """
    fake_root = tmp_path / 'repo'
    real = fake_root / 'configs' / 'api_keys.json'
    real.parent.mkdir(parents=True)
    real.write_text('{"keys": {}}\n')
    before = hashlib.sha256(real.read_bytes()).hexdigest()

    monkeypatch.setattr(paths, 'ROOT', fake_root)

    created = api_keys.create('sintetica-aislamiento')

    after = hashlib.sha256(real.read_bytes()).hexdigest()
    assert before == after, 'el almacén real de claves fue modificado'
    # La clave sintética quedó en el almacén temporal.
    assert api_keys.verify(created['key']) is not None


def test_recordings_confined_to_temp():
    """Las grabaciones de prueba quedan confinadas al directorio temporal."""
    repo_rec = paths.ROOT / 'recordings'
    before = sorted(p.name for p in repo_rec.iterdir()) if repo_rec.exists() else []

    assert recording.RECORDINGS_DIR == Path(os.environ['MAGENTA_RECORDINGS_DIR'])
    assert paths.ROOT not in recording.RECORDINGS_DIR.parents

    audio = np.zeros((480, 2), dtype=np.float32)
    d = recording.record_session(audio, audio, {'sintetico': True})

    assert d.parent == recording.RECORDINGS_DIR
    assert paths.ROOT not in d.parents

    after = sorted(p.name for p in repo_rec.iterdir()) if repo_rec.exists() else []
    assert before == after, 'el directorio real de grabaciones fue modificado'


def test_config_dir_override_and_independence(monkeypatch, tmp_path):
    """La configuración es configurable e independiente entre directorios."""
    # El conftest fija MAGENTA_CONFIG_DIR globalmente; retirarlo aquí permite
    # comprobar el valor por defecto de producción.
    monkeypatch.delenv('MAGENTA_CONFIG_DIR', raising=False)
    # Sin override, se usa la configuración del repositorio.
    assert paths.config_dir() == paths.ROOT / 'configs'

    a = tmp_path / 'cfg_a'
    b = tmp_path / 'cfg_b'
    a.mkdir()
    b.mkdir()
    (a / 'presets.json').write_text('{"presets": {"a": {}}}')
    (b / 'presets.json').write_text('{"presets": {"b": {}}}')

    monkeypatch.setenv('MAGENTA_CONFIG_DIR', str(a))
    assert paths.config_dir() == a
    monkeypatch.setenv('MAGENTA_CONFIG_DIR', str(b))
    assert paths.config_dir() == b
    assert paths.config_dir() != a


def test_udp_socket_released_after_close():
    """Un canal UDP cerrado libera su puerto para ser reutilizado."""
    from transport.channel import AudioChannel

    ch = AudioChannel(local_port=0)
    port = ch.bound_port
    assert port > 0
    ch.close()

    # El puerto efímero vuelve a estar disponible.
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        s.bind(('127.0.0.1', port))
        assert s.getsockname()[1] == port
    finally:
        s.close()


def test_fresh_store_does_not_inherit_previous_state(tmp_path, monkeypatch):
    """Un almacén nuevo (equivalente a una ejecución consecutiva) no hereda estado."""
    monkeypatch.setenv('MAGENTA_API_KEYS', '')

    a = ApiKeyStore(tmp_path / 'a.json')
    created = a.create('sintetica-a')
    assert a.verify(created['key']) is not None

    b = ApiKeyStore(tmp_path / 'b.json')
    assert b.verify(created['key']) is None
    assert b.list() == []


def test_imported_modules_use_configured_temp_paths():
    """Los módulos ya importados respetaron las rutas configuradas para el test."""
    assert recording.RECORDINGS_DIR == Path(os.environ['MAGENTA_RECORDINGS_DIR'])
    assert api_keys.path == Path(os.environ['MAGENTA_API_KEYS_PATH'])


def test_production_defaults_without_overrides(monkeypatch, tmp_path):
    """Sin overrides, la configuración de producción conserva sus valores por defecto.

    Las credenciales y las grabaciones viven ahora fuera del repositorio (XDG);
    la configuración de código (presets/perfiles) sigue dentro del proyecto.
    """
    for var in ('MAGENTA_API_KEYS_PATH', 'MAGENTA_RECORDINGS_DIR',
                'MAGENTA_CONFIG_DIR', 'MAGENTA_AUTH_TOKEN_PATH',
                'MAGENTA_DEVICE_SESSIONS_PATH', 'MAGENTA_STATE_DIR',
                'MAGENTA_CREDENTIALS_DIR'):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv('XDG_STATE_HOME', raising=False)
    monkeypatch.delenv('XDG_DATA_HOME', raising=False)
    home = tmp_path / 'home'
    home.mkdir()
    monkeypatch.setenv('HOME', str(home))

    # Configuración de código (distribuida con la aplicación).
    assert paths.config_dir() == paths.ROOT / 'configs'
    # Datos del usuario (grabaciones/proyectos/versiones) -> XDG data.
    data_home = home / '.local' / 'share' / 'magenta-linux'
    assert paths.recordings_dir() == data_home / 'recordings'
    assert paths.projects_dir() == data_home / 'recordings' / 'projects'
    assert paths.ROOT not in paths.recordings_dir().parents

    # Credenciales: XDG, fuera del repositorio.
    assert paths.state_dir() == home / '.local' / 'state' / 'magenta-linux'
    assert paths.credentials_dir() == paths.state_dir() / 'credentials'
    assert paths.api_keys_path() == paths.credentials_dir() / 'api_keys.json'
    assert paths.auth_token_path() == paths.credentials_dir() / 'auth_token'
    assert paths.device_sessions_path() == paths.credentials_dir() / 'device_sessions.json'
    assert paths.ROOT not in paths.api_keys_path().parents
    assert paths.ROOT not in paths.auth_token_path().parents


# --------------------------------------------------------------- token
def test_token_credentials_are_synthetic():
    """La suite fija token y claves sintéticos, sin heredar credenciales reales."""
    assert os.environ['MAGENTA_AUTH_TOKEN'] == 'test-auth-token-4-1-1'
    assert os.environ['MAGENTA_API_KEYS'] == 'mg_testkey'


def test_auth_token_path_isolated_to_session_tmp():
    """El override del archivo de token queda dentro del temporal de la sesión."""
    p = Path(os.environ['MAGENTA_AUTH_TOKEN_PATH'])
    assert paths.ROOT not in p.parents


def test_write_token_file_respects_override_and_preserves_sentinel(tmp_path, monkeypatch):
    """El override de ruta protege el centinela que representa el archivo real."""
    import server.app as app_module

    fake_root = tmp_path / 'repo'
    sentinel = fake_root / '.auth_token'
    fake_root.mkdir()
    sentinel.write_text('token-real-centinela\n')
    before = hashlib.sha256(sentinel.read_bytes()).hexdigest()

    override = tmp_path / 'override' / '.auth_token'
    monkeypatch.setattr(paths, 'ROOT', fake_root)
    monkeypatch.setenv('MAGENTA_AUTH_TOKEN_PATH', str(override))

    app_module.write_token_file()

    assert hashlib.sha256(sentinel.read_bytes()).hexdigest() == before, \
        'el archivo real de token fue modificado'
    assert override.exists()
    assert (override.stat().st_mode & 0o777) == 0o600
    assert override.read_text() == app_module.AUTH_TOKEN + '\n'


def test_write_token_file_creates_0600(tmp_path, monkeypatch):
    """El archivo de token nace directamente con permisos 0600."""
    import server.app as app_module
    p = tmp_path / 'nuevo' / '.auth_token'
    monkeypatch.setenv('MAGENTA_AUTH_TOKEN_PATH', str(p))
    app_module.write_token_file()
    assert (p.stat().st_mode & 0o777) == 0o600
    assert p.read_text() == app_module.AUTH_TOKEN + '\n'


def test_write_token_file_reapplies_0600_to_existing(tmp_path, monkeypatch):
    """Al reutilizar un archivo existente, se reaplica el modo 0600."""
    import server.app as app_module
    p = tmp_path / 'existente' / '.auth_token'
    p.parent.mkdir()
    p.write_text('valor previo\n')
    p.chmod(0o644)
    monkeypatch.setenv('MAGENTA_AUTH_TOKEN_PATH', str(p))
    app_module.write_token_file()
    assert (p.stat().st_mode & 0o777) == 0o600
    assert p.read_text() == app_module.AUTH_TOKEN + '\n'


def test_token_file_independent_across_sessions(tmp_path, monkeypatch):
    """Dos rutas de override distintas producen archivos independientes."""
    import server.app as app_module
    a = tmp_path / 'sesion_a' / '.auth_token'
    b = tmp_path / 'sesion_b' / '.auth_token'
    monkeypatch.setenv('MAGENTA_AUTH_TOKEN_PATH', str(a))
    app_module.write_token_file()
    monkeypatch.setenv('MAGENTA_AUTH_TOKEN_PATH', str(b))
    app_module.write_token_file()
    assert a.exists() and b.exists()
    assert a.read_text() == app_module.AUTH_TOKEN + '\n'
    assert b.read_text() == app_module.AUTH_TOKEN + '\n'


def test_token_env_propagates_to_subprocess():
    """Un proceso secundario hereda y respeta la configuración temporal."""
    env = dict(os.environ)
    code = (
        "from server import paths\n"
        "print(paths.auth_token_path())\n"
    )
    r = subprocess.run([sys.executable, '-c', code], env=env,
                       capture_output=True, text=True,
                       cwd=str(paths.ROOT))
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == os.environ['MAGENTA_AUTH_TOKEN_PATH']
