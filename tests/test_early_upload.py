"""Autenticación y límite tempranos de subida.

Verifica que la decisión de rechazo (401 por credencial ausente/inválida y 413
por exceso de tamaño) se produce **antes** de recibir el cuerpo completo, tanto
con ``TestClient`` (en proceso) como contra una instancia temporal de uvicorn
(punto de entrada real, socket crudo). Datos sintéticos y límites reducidos.
"""
from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import server.app as app_module

TOKEN = app_module.AUTH_TOKEN
ADMIN = {'Authorization': f'Bearer {TOKEN}'}
plain = TestClient(app_module.app)
authed = TestClient(app_module.app, headers=ADMIN)
REPO = Path(app_module.__file__).resolve().parent.parent


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture(scope='module')
def uvicorn_server(tmp_path_factory):
    """Instancia temporal de uvicorn con límite de 1 MB y credenciales sintéticas."""
    port = _free_port()
    token = 'sintetico-early-limit'
    env = dict(os.environ)
    env.update({
        'JAX_PLATFORMS': 'cpu',
        'PYTHONDONTWRITEBYTECODE': '1',
        'MAGENTA_AUTH_TOKEN': token,
        'MAGENTA_API_KEYS': 'mg_testkey',
        'MAGENTA_API_KEYS_PATH': str(tmp_path_factory.mktemp('cfg') / 'keys.json'),
        'MAGENTA_RECORDINGS_DIR': str(tmp_path_factory.mktemp('rec')),
        'MAGENTA_AUTH_TOKEN_PATH': str(tmp_path_factory.mktemp('tok') / 'auth_token'),
        'MAGENTA_CONFIG_DIR': str(tmp_path_factory.mktemp('cfgdir')),
        'MAGENTA_MAX_UPLOAD_MB': '1',
    })
    proc = subprocess.Popen(
        [sys.executable, '-m', 'server.app', '--no-gpu',
         '--host', '127.0.0.1', '--port', str(port)],
        cwd=str(REPO), env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(150):
        try:
            urllib.request.urlopen(f'http://127.0.0.1:{port}/api/v1/health', timeout=1)
            break
        except Exception:
            time.sleep(0.1)
    else:
        proc.terminate()
        raise RuntimeError('el servidor uvicorn temporal no arrancó')
    yield port, token
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()


def _read_response(sock: socket.socket, timeout: float = 4.0) -> bytes:
    sock.settimeout(timeout)
    data = b''
    try:
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                break
            data += chunk
            if b'\r\n\r\n' in data:
                break
    except socket.timeout:
        pass
    return data


# ------------------------------------------------------------------ TestClient
def test_401_before_body_without_credential(monkeypatch):
    monkeypatch.setattr(app_module, 'max_upload_bytes', lambda: 1024)
    r = plain.post('/api/generate', content=b'\x00' * 64,
                   headers={'Content-Type': 'application/octet-stream'})
    assert r.status_code == 401


def test_413_content_length_declared_over_limit(monkeypatch):
    monkeypatch.setattr(app_module, 'max_upload_bytes', lambda: 1024)
    r = authed.post('/api/generate', content=b'\x00' * 2048,
                    headers={'Content-Type': 'application/octet-stream'})
    assert r.status_code == 413


def test_legitimate_upload_reaches_endpoint(monkeypatch):
    """Una subida válida y por debajo del límite no es bloqueada por el middleware."""
    import io

    import numpy as np
    import soundfile as sf

    monkeypatch.setattr(app_module, 'max_upload_bytes', lambda: 5_000_000)
    buf = io.BytesIO()
    sf.write(buf, np.zeros((48000, 2), np.float32), 48000, format='WAV')
    buf.seek(0)
    r = authed.post('/api/analyze', files={'file': ('t.wav', buf, 'audio/wav')})
    assert r.status_code == 200


# ------------------------------------------------------------------ uvicorn
def test_uvicorn_401_before_full_body(uvicorn_server):
    """Sin credencial, con un cuerpo declarado de 8 MB del que solo se envían
    64 kB: el servidor responde 401 sin esperar el resto del cuerpo."""
    port, _ = uvicorn_server
    s = socket.create_connection(('127.0.0.1', port), timeout=5)
    req = (f'POST /api/generate HTTP/1.1\r\n'
           f'Host: 127.0.0.1:{port}\r\n'
           f'Content-Length: 8388608\r\n'
           f'Content-Type: application/octet-stream\r\n'
           f'Connection: close\r\n\r\n').encode() + (b'\x00' * 65536)
    s.sendall(req)
    resp = _read_response(s)
    s.close()
    assert b'HTTP/1.1 401' in resp, resp[:200]


def test_uvicorn_413_before_full_body(uvicorn_server):
    """Con credencial válida, un cuerpo declarado de 8 MB del que solo se envían
    64 kB: el servidor responde 413 sin esperar el resto del cuerpo."""
    port, token = uvicorn_server
    s = socket.create_connection(('127.0.0.1', port), timeout=5)
    req = (f'POST /api/generate HTTP/1.1\r\n'
           f'Host: 127.0.0.1:{port}\r\n'
           f'Authorization: Bearer {token}\r\n'
           f'Content-Length: 8388608\r\n'
           f'Content-Type: application/octet-stream\r\n'
           f'Connection: close\r\n\r\n').encode() + (b'\x00' * 65536)
    s.sendall(req)
    resp = _read_response(s)
    s.close()
    assert b'HTTP/1.1 413' in resp, resp[:200]


def test_uvicorn_413_chunked_over_limit(uvicorn_server):
    """Con credencial válida y Transfer-Encoding: chunked (multipart), superar
    el límite produce 413 sin que el cuerpo completo se materialice."""
    port, token = uvicorn_server
    boundary = '----mlboundary'
    file_data = b'\x00' * (2 * 1024 * 1024)  # 2 MiB > límite de 1 MiB
    body = (f'--{boundary}\r\n'
            f'Content-Disposition: form-data; name="file"; filename="t.wav"\r\n'
            f'Content-Type: audio/wav\r\n\r\n').encode() + file_data + \
           (f'\r\n--{boundary}--\r\n').encode()

    s = socket.create_connection(('127.0.0.1', port), timeout=5)
    header = (f'POST /api/generate HTTP/1.1\r\n'
              f'Host: 127.0.0.1:{port}\r\n'
              f'Authorization: Bearer {token}\r\n'
              f'Transfer-Encoding: chunked\r\n'
              f'Content-Type: multipart/form-data; boundary={boundary}\r\n'
              f'Connection: close\r\n\r\n').encode()
    s.sendall(header)
    try:
        for i in range(0, len(body), 65536):
            chunk = body[i:i + 65536]
            s.sendall(f'{len(chunk):x}\r\n'.encode() + chunk + b'\r\n')
        s.sendall(b'0\r\n\r\n')
    except (BrokenPipeError, ConnectionResetError):
        pass  # el servidor puede cortar en cuanto detecta el exceso
    resp = _read_response(s, timeout=6.0)
    s.close()
    assert b'HTTP/1.1 413' in resp, resp[:200]
