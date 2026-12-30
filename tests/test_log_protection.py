"""Protección de registros: no imprimir ni registrar credenciales.

Verifica con credenciales sintéticas que:

- El mensaje de arranque no imprime el token completo (solo la ruta del archivo).
- La salida estándar y de error de un arranque real del servidor no contiene el
  token, la clave ni cabeceras de autorización.
- Las respuestas de error (401/403) no filtran credenciales.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from fastapi.testclient import TestClient

import server.app as app_module

REPO = Path(app_module.__file__).resolve().parent.parent
plain = TestClient(app_module.app)


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_startup_banner_hides_token(monkeypatch):
    monkeypatch.setenv('MAGENTA_AUTH_TOKEN', 'token-secreto-banner')
    monkeypatch.setenv('MAGENTA_AUTH_TOKEN_PATH', '/tmp/falso/auth_token')
    banner = app_module._startup_banner('127.0.0.1', 7860)
    assert 'token-secreto-banner' not in banner
    assert '/tmp/falso/auth_token' in banner  # indica dónde obtenerla
    assert 'cat ' in banner


def test_resolve_token_does_not_print(monkeypatch, capsys, tmp_path):
    monkeypatch.delenv('MAGENTA_AUTH_TOKEN', raising=False)
    tok = tmp_path / 'creds' / 'auth_token'
    monkeypatch.setenv('MAGENTA_AUTH_TOKEN_PATH', str(tok))
    monkeypatch.setattr(app_module, 'AUTH_TOKEN', None)
    app_module.ensure_auth_token(rotate=False)
    app_module.write_token_file()
    captured = capsys.readouterr()
    assert captured.out == ''
    assert captured.err == ''


def test_server_startup_does_not_log_secrets(tmp_path):
    token = 'token-secreto-sintetico-b6'
    key = 'mg_clave_secreta_b6'
    st = tmp_path
    for d in ('home', 'tmp', 'creds', 'rec', 'cfg'):
        (st / d).mkdir(parents=True, exist_ok=True)
    port = _free_port()
    env = dict(os.environ)
    env.update({
        'HOME': str(st / 'home'),
        'XDG_STATE_HOME': str(st / 'home' / '.local' / 'state'),
        'TMPDIR': str(st / 'tmp'),
        'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONUNBUFFERED': '1',
        'JAX_PLATFORMS': 'cpu',
        'MAGENTA_AUTH_TOKEN': token,
        'MAGENTA_API_KEYS': key,
        'MAGENTA_API_KEYS_PATH': str(st / 'creds' / 'api_keys.json'),
        'MAGENTA_AUTH_TOKEN_PATH': str(st / 'creds' / 'auth_token'),
        'MAGENTA_RECORDINGS_DIR': str(st / 'rec'),
        'MAGENTA_CONFIG_DIR': str(st / 'cfg'),
    })
    proc = subprocess.Popen(
        [sys.executable, '-m', 'server.app', '--no-gpu',
         '--host', '127.0.0.1', '--port', str(port)],
        cwd=str(REPO), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        base = f'http://127.0.0.1:{port}'
        for _ in range(150):
            try:
                urllib.request.urlopen(base + '/api/v1/health', timeout=1)
                break
            except Exception:
                time.sleep(0.1)
        # Ejercitar un 401 (sin credencial) y un 403 (clave cliente en ruta admin).
        import urllib.error
        for path, headers in (('/api/status', {}),
                              ('/api/v1/api_keys', {'X-API-Key': key})):
            req = urllib.request.Request(base + path, headers=headers)
            try:
                urllib.request.urlopen(req, timeout=2)
            except urllib.error.HTTPError:
                pass
    finally:
        proc.terminate()
        try:
            out, err = proc.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate(timeout=5)

    combined = (out or '') + (err or '')
    assert token not in combined
    assert key not in combined
    assert 'Authorization:' not in combined


def test_error_responses_do_not_leak_credentials():
    r = plain.get('/api/status', headers={'Authorization': 'Bearer incorrecta'})
    assert r.status_code == 401
    assert app_module.AUTH_TOKEN not in r.text

    r2 = plain.get('/api/v1/resources', headers={'X-API-Key': 'mg_incorrecta'})
    assert r2.status_code == 401
    assert 'mg_incorrecta' not in r2.text

    # 403 (rol insuficiente) tampoco filtra la clave.
    from server.api_keys import api_keys
    client_key = api_keys.create('b6-sintetica', role='client')['key']
    r3 = plain.get('/api/v1/api_keys', headers={'X-API-Key': client_key})
    assert r3.status_code == 403
    assert client_key not in r3.text
