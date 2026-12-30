"""Pruebas del guion de arranque `scripts/start-jam.sh`.

El guion se ejecuta como proceso real contra un **servidor HTTP local temporal**
que simula el plano de control (health/model-status/status) y contra un **cliente
simulado** (``MAGENTA_CLIENT_CMD``). No se realizan conexiones SSH reales: se
inyecta un ``ssh`` falso en ``PATH``. Todo es sintético y aislado en temporales.

Se comprueba que el guion:

- usa los puntos de estado públicos (``/api/v1/health`` y ``/api/v1/model/status``)
  y distingue servidor/modelo/credencial/sesión;
- no imprime la credencial ni la pasa como argumento de línea de comandos
  (se entrega por ``MAGENTA_AUTH_TOKEN``);
- respeta la política de red protegida y la sesión ocupada;
- termina con estados de error claros sin dejar procesos propios huérfanos.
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
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / 'scripts' / 'start-jam.sh'


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(('127.0.0.1', 0))
    p = s.getsockname()[1]
    s.close()
    return p


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        fake: 'FakeControlPlane' = self.server.fake
        fake.hits.append(self.path)
        if self.path == '/api/v1/health':
            self._json(200, {'status': 'ok', 'model_loaded': True})
        elif self.path == '/api/v1/model/status':
            fake._model_requests += 1
            if fake.model_state == 'loading':
                if fake._model_requests > fake.loading_requests:
                    self._json(200, {'model': 'loaded', 'loaded': True})
                else:
                    self._json(200, {'model': 'loading', 'loaded': False})
            elif fake.model_state == 'error':
                self._json(200, {'model': 'error', 'loaded': False})
            else:
                self._json(200, {'model': 'loaded', 'loaded': True})
        elif self.path == '/api/status':
            auth = self.headers.get('Authorization', '')
            if auth == 'Bearer ' + fake.valid_token:
                self._json(200, {'transport_active': fake.transport_active,
                                 'session_active': fake.transport_active})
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

    def log_message(self, *args) -> None:  # silenciar el registro
        pass


class FakeControlPlane:
    """Plano de control HTTP local y configurable (simulación de `server.app`)."""

    def __init__(self, valid_token: str, model_state: str = 'loaded',
                 transport_active: bool = False, loading_requests: int = 0):
        self.valid_token = valid_token
        self.model_state = model_state
        self.transport_active = transport_active
        self.loading_requests = loading_requests
        self.hits: list[str] = []
        self._model_requests = 0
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

    def args(self) -> list[str]:
        """Argumentos para que el guion apunte a este plano de control."""
        return ['--server', '127.0.0.1', '--http-port', str(self.port)]


def _write_executable(path: Path, content: str) -> None:
    path.write_text(content)
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def _base_env(tmp: Path) -> dict:
    home = tmp / 'home'
    home.mkdir(exist_ok=True)
    bin_dir = tmp / 'bin'
    bin_dir.mkdir(exist_ok=True)
    # `ssh` falso: registra la invocación y no realiza conexiones reales.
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
        'MODEL_LOAD_TIMEOUT': '9',
        'SERVER_START_TIMEOUT': '3',
    }


def _run_start_jam(tmp: Path, env_extra: dict, args: list[str],
                   timeout: int = 40) -> subprocess.CompletedProcess:
    env = _base_env(tmp)
    env.update(env_extra)
    return subprocess.run(
        [str(SCRIPT), *args], cwd=str(REPO), env=env,
        capture_output=True, text=True, timeout=timeout,
    )


def test_successful_start_no_secrets_in_argv_or_output(tmp_path):
    """Arranque satisfactorio: credencial por entorno, nunca en argv ni en logs."""
    token = 'tok-admin-sintetico'
    cp = FakeControlPlane(token)
    cp.start()
    try:
        client_out = tmp_path / 'client.json'
        fake_client = tmp_path / 'fake-client'
        _write_executable(fake_client, (
            '#!/usr/bin/env python3\n'
            'import json, os, sys\n'
            'with open(os.environ["FAKE_CLIENT_OUT"], "w") as f:\n'
            '    json.dump({"argv": sys.argv[1:],\n'
            '               "token": os.environ.get("MAGENTA_AUTH_TOKEN")}, f)\n'
        ))
        r = _run_start_jam(tmp_path, {
            'MAGENTA_AUTH_TOKEN': token,
            'MAGENTA_CLIENT_CMD': str(fake_client),
            'FAKE_CLIENT_OUT': str(client_out),
        }, cp.args())
        out = r.stdout + '\n' + r.stderr
        assert r.returncode == 0, out
        assert 'servidor iniciado' in out
        assert 'modelo preparado' in out
        assert 'credencial válida' in out
        assert 'LISTO PARA TOCAR' in out
        # La credencial nunca aparece en la salida del guion.
        assert token not in out
        # El cliente recibió la credencial por entorno y NO por argumento.
        rec = json.loads(client_out.read_text())
        assert rec['token'] == token
        assert token not in rec['argv']
        assert '--server' in rec['argv']
        # El guion usa el punto público de disponibilidad, no /api/status sin
        # credencial: la primera comprobación es /api/v1/health.
        assert cp.hits[0] == '/api/v1/health'
        assert '/api/v1/model/status' in cp.hits
    finally:
        cp.stop()


def test_server_unavailable(tmp_path):
    """Servidor no disponible: error claro sin esperas de minutos."""
    dead = _free_port()
    r = _run_start_jam(tmp_path, {'MAGENTA_AUTH_TOKEN': 'tok'},
                       ['--server', '127.0.0.1', '--http-port', str(dead)],
                       timeout=15)
    assert r.returncode == 1
    assert 'servidor no disponible' in r.stderr


def test_model_loading_then_ready(tmp_path):
    """Servidor que tarda en estar preparado: distingue cargándose de preparado."""
    token = 'tok-admin-sintetico'
    cp = FakeControlPlane(token, model_state='loading', loading_requests=1)
    cp.start()
    try:
        client_out = tmp_path / 'client.json'
        fake_client = tmp_path / 'fake-client'
        _write_executable(fake_client, (
            '#!/usr/bin/env python3\n'
            'import json, os, sys\n'
            'open(os.environ["FAKE_CLIENT_OUT"], "w").write("{}")\n'
        ))
        r = _run_start_jam(tmp_path, {
            'MAGENTA_AUTH_TOKEN': token,
            'MAGENTA_CLIENT_CMD': str(fake_client),
            'FAKE_CLIENT_OUT': str(client_out),
        }, cp.args())
        out = r.stdout + '\n' + r.stderr
        assert r.returncode == 0, out
        assert 'cargándose' in out
        assert 'modelo preparado' in out
    finally:
        cp.stop()


def test_model_error(tmp_path):
    """Modelo en estado error: se identifica inmediatamente."""
    token = 'tok-admin-sintetico'
    cp = FakeControlPlane(token, model_state='error')
    cp.start()
    try:
        r = _run_start_jam(tmp_path, {'MAGENTA_AUTH_TOKEN': token}, cp.args())
        assert r.returncode == 1
        assert 'no pudo cargarse' in r.stderr
    finally:
        cp.stop()


def test_invalid_credential(tmp_path):
    """Credencial inválida: 401 distinguido de ausencia de credencial."""
    cp = FakeControlPlane('tok-buena')
    cp.start()
    try:
        r = _run_start_jam(tmp_path, {'MAGENTA_AUTH_TOKEN': 'tok-mala'}, cp.args())
        assert r.returncode == 1
        assert 'credencial inválida' in r.stderr
    finally:
        cp.stop()


def test_absent_credential(tmp_path):
    """Ausencia de credencial: error claro sin intentar iniciar el cliente."""
    cp = FakeControlPlane('tok-buena')
    cp.start()
    try:
        # Sin MAGENTA_AUTH_TOKEN y sin archivo local de token.
        r = _run_start_jam(tmp_path, {}, cp.args())
        assert r.returncode == 1
        assert 'credencial ausente' in r.stderr
    finally:
        cp.stop()


def test_session_busy_not_substituted(tmp_path):
    """Sesión ocupada: no se sustituye automáticamente (respeta 409)."""
    token = 'tok-admin-sintetico'
    cp = FakeControlPlane(token, transport_active=True)
    cp.start()
    try:
        r = _run_start_jam(tmp_path, {'MAGENTA_AUTH_TOKEN': token}, cp.args())
        assert r.returncode == 1
        assert 'sesión ocupada' in r.stderr
    finally:
        cp.stop()


def test_remote_unprotected_rejected(tmp_path):
    """Conexión remota no autorizada: se rechaza antes de enviar secretos.

    El mensaje proviene de la política centralizada (`transport/netpolicy.py`), que
    se reutiliza desde el guion en lugar de una comprobación simplificada.
    """
    r = _run_start_jam(tmp_path, {'MAGENTA_AUTH_TOKEN': 'tok'},
                       ['--server', '192.168.1.50'])
    assert r.returncode == 1
    assert 'plano de control remoto sin protección' in r.stderr
    assert 'MAGENTA_PROTECTED_NETS' in r.stderr


def test_no_authorization_sent_to_unprotected_destination(tmp_path):
    """Un destino no autorizado recibe cero cabeceras Authorization.

    Con ``MAGENTA_PROTECTED_NETS`` declarada pero sin incluir al destino, la mera
    existencia de la variable no autoriza: la política se comprueba antes de
    enviar secretos (reutilizando ``transport/netpolicy.py``), y el guion termina
    antes de cualquier petición autenticada.
    """
    token = 'tok-admin-sintetico'
    curl_log = tmp_path / 'curl.log'
    # `curl` falso: registra argumentos y stdin (cabeceras) como instrumentación
    # defensiva; si el guion enviara el token, quedaría registrado aquí.
    (tmp_path / 'bin').mkdir(parents=True, exist_ok=True)
    _write_executable(tmp_path / 'bin' / 'curl', (
        '#!/usr/bin/env bash\n'
        'echo "ARGS: $*" >> "$CURL_LOG"\n'
        'cat >> "$CURL_LOG" 2>/dev/null\n'
        'exit 0\n'
    ))
    r = _run_start_jam(tmp_path, {
        'MAGENTA_AUTH_TOKEN': token,
        'MAGENTA_PROTECTED_NETS': '100.64.0.0/10',
        'CURL_LOG': str(curl_log),
    }, ['--server', '192.168.77.1'])
    assert r.returncode == 1
    assert 'plano de control remoto sin protección' in r.stderr
    assert 'MAGENTA_PROTECTED_NETS' in r.stderr
    # Cero cabeceras Authorization hacia el destino rechazado.
    if curl_log.exists():
        content = curl_log.read_text()
        assert 'Authorization' not in content
        assert '/api/status' not in content


def test_declared_protected_net_is_authorized(tmp_path):
    """Con una red declarada que sí incluye al destino, la política permite avanzar.

    La validación real (resolución + pertenencia a la red) reemplaza a la
    comprobación simplificada de "env no vacío".
    """
    token = 'tok-admin-sintetico'
    cp = FakeControlPlane(token)
    cp.start()
    try:
        client_out = tmp_path / 'client.json'
        fake_client = tmp_path / 'fake-client'
        _write_executable(fake_client, (
            '#!/usr/bin/env python3\n'
            'import json, os\n'
            'with open(os.environ["FAKE_CLIENT_OUT"], "w") as f:\n'
            '    json.dump({"token": os.environ.get("MAGENTA_AUTH_TOKEN")}, f)\n'
        ))
        r = _run_start_jam(tmp_path, {
            'MAGENTA_AUTH_TOKEN': token,
            'MAGENTA_CLIENT_CMD': str(fake_client),
            'FAKE_CLIENT_OUT': str(client_out),
            # La dirección 127.0.0.1 pertenece a la red declarada (además de ser
            # loopback); el punto a comprobar es que la validación no depende de
            # que la variable exista, sino del destino efectivo.
            'MAGENTA_PROTECTED_NETS': '127.0.0.0/8',
        }, cp.args())
        out = r.stdout + '\n' + r.stderr
        assert r.returncode == 0, out
        assert 'LISTO PARA TOCAR' in out
    finally:
        cp.stop()


def test_interruption_and_no_orphan_process(tmp_path):
    """El cliente iniciado recibe la señal y el proceso no deja hijos huérfanos."""
    token = 'tok-admin-sintetico'
    cp = FakeControlPlane(token)
    cp.start()
    try:
        sleeper = tmp_path / 'sleeper'
        _write_executable(sleeper, (
            '#!/usr/bin/env python3\n'
            'import signal, sys, time\n'
            'done = False\n'
            'def _stop(sig, frame):\n'
            '    global done\n'
            '    done = True\n'
            '# Instalar el manejador ANTES de anunciar "iniciado": así la señal\n'
            '# no puede llegar en la ventana entre la impresión y el try/except.\n'
            'signal.signal(signal.SIGINT, _stop)\n'
            'print("cliente-simulado-iniciado", flush=True)\n'
            'while not done:\n'
            '    time.sleep(0.05)\n'
            'print("cliente-simulado-detenido", flush=True)\n'
        ))
        env = _base_env(tmp_path)
        env.update({
            'MAGENTA_AUTH_TOKEN': token,
            'MAGENTA_CLIENT_CMD': str(sleeper),
        })
        proc = subprocess.Popen(
            [str(SCRIPT), *cp.args()], cwd=str(REPO), env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )
        deadline = time.time() + 15
        started = False
        while time.time() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            if 'cliente-simulado-iniciado' in line:
                started = True
                break
        assert started, 'el cliente simulado no arrancó'
        proc.send_signal(2)  # SIGINT, equivalente a Ctrl-C
        proc.wait(timeout=15)
        rest = proc.stdout.read()
        assert 'cliente-simulado-detenido' in rest
    finally:
        cp.stop()
