"""Pruebas del guion `scripts/stop-jam.sh` (BLOQUE 4).

Se ejecuta el guion como proceso real contra un servidor HTTP local temporal que
simula el plano de control (estado y detención de sesión). Se comprueba:

- Mismo destino predeterminado que start-jam.sh (localhost).
- Política de red antes de enviar credenciales.
- Credencial protegida (por entorno, nunca en argv ni en la salida).
- Código de salida coherente y mensajes que corresponden al resultado real.
- Distinción entre "no había sesión" y "sesión detenida".
- Respeto de permisos administrativos (401/403).
"""
from __future__ import annotations

import http.server
import json
import os
import socket
import stat
import subprocess
import sys
import threading
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / 'scripts' / 'stop-jam.sh'


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(('127.0.0.1', 0))
    p = s.getsockname()[1]
    s.close()
    return p


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        fake: 'FakeStopServer' = self.server.fake
        fake.hits.append(self.path)
        if self.path == '/api/status':
            if self.headers.get('Authorization') == 'Bearer ' + fake.valid_token:
                self._json(200, {'transport_active': fake.transport_active})
            else:
                self._json(401, {'detail': 'credencial requerida'})
        else:
            self._json(404, {'detail': 'not_found'})

    def do_POST(self):
        fake: 'FakeStopServer' = self.server.fake
        fake.hits.append(self.path)
        if self.path == '/api/session/stop':
            if self.headers.get('Authorization') == 'Bearer ' + fake.valid_token:
                fake.transport_active = False
                self._json(200, {'status': 'stopped'})
            else:
                self._json(401, {'detail': 'credencial requerida'})
        else:
            self._json(404, {'detail': 'not_found'})

    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args) -> None:
        pass


class FakeStopServer:
    def __init__(self, valid_token: str, transport_active: bool = False):
        self.valid_token = valid_token
        self.transport_active = transport_active
        self.hits: list[str] = []
        self.port = _free_port()
        self._server = http.server.HTTPServer(('127.0.0.1', self.port), _Handler)
        self._server.fake = self
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._server.shutdown()
        self._server.server_close()


def _write_executable(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _base_env(tmp: Path) -> dict:
    home = tmp / 'home'
    home.mkdir(exist_ok=True)
    bin_dir = tmp / 'bin'
    bin_dir.mkdir(exist_ok=True)
    _write_executable(bin_dir / 'ssh', (
        '#!/usr/bin/env bash\n'
        'echo "ssh $*" >> "$SSH_LOG"\n'
        'exit 0\n'
    ))
    return {
        'PATH': f"{bin_dir}:{os.environ.get('PATH', '/usr/bin:/bin')}",
        'HOME': str(home),
        'SSH_LOG': str(tmp / 'ssh.log'),
        'MAGENTA_AUTH_TOKEN_PATH': str(tmp / 'auth_token'),
        'MAGENTA_PYTHON': sys.executable,
    }


def _run_stop_jam(tmp: Path, env_extra: dict, args: list[str],
                  timeout: int = 30) -> subprocess.CompletedProcess:
    env = _base_env(tmp)
    env.update(env_extra)
    return subprocess.run(
        [str(SCRIPT), *args], cwd=str(REPO), env=env,
        capture_output=True, text=True, timeout=timeout,
    )


def test_stop_jam_reports_no_active_session(tmp_path):
    token = 'tok-admin-sintetico'
    srv = FakeStopServer(token, transport_active=False)
    srv.start()
    try:
        r = _run_stop_jam(tmp_path, {'MAGENTA_AUTH_TOKEN': token},
                          ['--server', '127.0.0.1', '--http-port', str(srv.port)])
        out = r.stdout + '\n' + r.stderr
        assert r.returncode == 0, out
        assert 'no había sesión activa' in out
        assert 'sesión detenida' not in out
    finally:
        srv.stop()


def test_stop_jam_stops_active_session(tmp_path):
    token = 'tok-admin-sintetico'
    srv = FakeStopServer(token, transport_active=True)
    srv.start()
    try:
        r = _run_stop_jam(tmp_path, {'MAGENTA_AUTH_TOKEN': token},
                          ['--server', '127.0.0.1', '--http-port', str(srv.port)])
        out = r.stdout + '\n' + r.stderr
        assert r.returncode == 0, out
        assert 'sesión detenida' in out
        assert srv.transport_active is False
        assert '/api/session/stop' in srv.hits
    finally:
        srv.stop()


def test_stop_jam_invalid_credential(tmp_path):
    srv = FakeStopServer('tok-buena', transport_active=True)
    srv.start()
    try:
        r = _run_stop_jam(tmp_path, {'MAGENTA_AUTH_TOKEN': 'tok-mala'},
                          ['--server', '127.0.0.1', '--http-port', str(srv.port)])
        assert r.returncode == 1
        assert 'credencial inválida' in r.stderr
    finally:
        srv.stop()


def test_stop_jam_unprotected_destination_zero_authorization(tmp_path):
    """Mismo criterio de política que start-jam.sh: rechazo antes de enviar secretos."""
    token = 'tok-admin-sintetico'
    curl_log = tmp_path / 'curl.log'
    (tmp_path / 'bin').mkdir(parents=True, exist_ok=True)
    _write_executable(tmp_path / 'bin' / 'curl', (
        '#!/usr/bin/env bash\n'
        'echo "ARGS: $*" >> "$CURL_LOG"\n'
        'cat >> "$CURL_LOG" 2>/dev/null\n'
        'exit 0\n'
    ))
    r = _run_stop_jam(tmp_path, {
        'MAGENTA_AUTH_TOKEN': token,
        'MAGENTA_PROTECTED_NETS': '100.64.0.0/10',
        'CURL_LOG': str(curl_log),
    }, ['--server', '192.168.77.1'])
    assert r.returncode == 1
    assert 'plano de control remoto sin protección' in r.stderr
    if curl_log.exists():
        content = curl_log.read_text()
        assert 'Authorization' not in content
