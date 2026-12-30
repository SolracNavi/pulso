"""Prueba principal de aceptación: `scripts/start-jam.sh` sin ``--server``.

Ejecuta el recorrido completo con el punto de entrada real del usuario final:

- Servidor HTTP temporal real (uvicorn + ``server.app`` con motor simulado eco).
- ``SessionManager`` y ``AudioServer`` reales; transporte UDP v3 real.
- Cliente musical real (``client/audio_client.py``) lanzado por el guion.
- Dispositivo ``sounddevice`` simulado (por ``PYTHONPATH``) y motor simulado.

Verifica: arranque con ``localhost`` (destino predeterminado), audio válido en el
dispositivo simulado, cierre con Ctrl-C (SIGINT), liberación de la sesión, un
segundo arranque con el mismo comando, nuevo intercambio de audio y cierre
definitivo con limpieza. No sustituye al cliente real por una simulación del
propio cliente: solo se simulan motor y dispositivo de audio.
"""
from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / 'scripts' / 'start-jam.sh'
SIM_DIR = REPO / 'tests' / 'client_sim'
VENV_PY = Path(sys.executable)
TOKEN = 'tok-admin-sintetico-e2e'
SILENCE_THRESHOLD = 0.05


def _free_port(kind: str = 'tcp') -> int:
    socktype = socket.SOCK_STREAM if kind == 'tcp' else socket.SOCK_DGRAM
    s = socket.socket(socket.AF_INET, socktype)
    s.bind(('127.0.0.1', 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _base_env(tmp_path: Path, http_port: int, udp_port: int) -> dict:
    home = tmp_path / 'home'
    state = tmp_path / 'state'
    creds = tmp_path / 'creds'
    for d in (home, state, creds, tmp_path / 'recordings', tmp_path / 'configs',
              tmp_path / 'tmp'):
        d.mkdir(parents=True, exist_ok=True)
    return {
        'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
        'HOME': str(home),
        'TMPDIR': str(tmp_path / 'tmp'),
        'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONUNBUFFERED': '1',
        'JAX_PLATFORMS': 'cpu',
        'MAGENTA_AUTH_TOKEN': TOKEN,
        'MAGENTA_AUTH_TOKEN_PATH': str(creds / 'auth_token'),
        'MAGENTA_DEVICE_SESSIONS_PATH': str(creds / 'device_sessions.json'),
        'MAGENTA_API_KEYS_PATH': str(creds / 'api_keys.json'),
        'MAGENTA_STATE_DIR': str(state),
        'MAGENTA_CREDENTIALS_DIR': str(state / 'credentials'),
        'MAGENTA_RECORDINGS_DIR': str(tmp_path / 'recordings'),
        'MAGENTA_CONFIG_DIR': str(tmp_path / 'configs'),
        'MAGENTA_API_KEYS': '',
        'MAGENTA_ADMIN_API_KEY': '',
        'MAGENTA_PYTHON': str(VENV_PY),
        'HTTP_PORT': str(http_port),
        'UDP_PORT': str(udp_port),
        'MODEL_LOAD_TIMEOUT': '6',
    }


def _server_env(env: dict, http_port: int, udp_port: int) -> dict:
    e = dict(env)
    e.update({
        'SIM_HTTP_PORT': str(http_port),
        'MAGENTA_AUDIO_PORT': str(udp_port),
        'SIM_DELAY_MS': '10',
    })
    return e


def _wait_health(base: str, proc: subprocess.Popen) -> None:
    for _ in range(150):
        try:
            urllib.request.urlopen(base + '/api/v1/health', timeout=1)
            return
        except Exception:
            if proc.poll() is not None:
                err = proc.stderr.read().decode() if proc.stderr else ''
                raise RuntimeError('sim_server no arrancó: ' + err[:500])
            time.sleep(0.1)
    proc.terminate()
    raise RuntimeError('sim_server no arrancó (timeout)')


def _status(base: str) -> dict:
    req = urllib.request.Request(base + '/api/status',
                                 headers={'Authorization': 'Bearer ' + TOKEN})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode('utf-8'))


def _analyze_sd_log(sd_log: Path) -> dict:
    if not sd_log.exists():
        return {'captured': 0, 'reproduced': 0}
    entries = json.loads(sd_log.read_text())
    reproduced = sum(1 for e in entries if e['rms_out'] > SILENCE_THRESHOLD)
    return {'captured': len(entries), 'reproduced': reproduced}


def _wait_for(proc: subprocess.Popen, log_path: Path, marker: str,
              timeout: float = 25.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        if log_path.exists() and marker in log_path.read_text():
            return True
        time.sleep(0.2)
    return False


def _run_start_jam(tmp_path: Path, http_port: int, udp_port: int, sd_log: Path,
                   log_path: Path) -> subprocess.Popen:
    env = _base_env(tmp_path, http_port, udp_port)
    env['PYTHONPATH'] = str(SIM_DIR)  # sounddevice simulado
    env['SIM_SD_LOG'] = str(sd_log)
    log = open(log_path, 'w')
    return subprocess.Popen(
        [str(SCRIPT)],  # sin --server: destino predeterminado localhost
        cwd=str(REPO), env=env, stdout=log, stderr=subprocess.STDOUT, text=True,
    )


def _ctrl_c(proc: subprocess.Popen) -> int:
    if proc.poll() is None:
        proc.send_signal(signal.SIGINT)
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    return proc.returncode


def test_start_jam_default_localhost_twice(tmp_path, proc_registry):
    """Arranque completo sin --server, dos veces consecutivas con Ctrl-C intermedio."""
    http_port, udp_port = _free_port('tcp'), _free_port('udp')
    base = f'http://127.0.0.1:{http_port}'
    srv = proc_registry(subprocess.Popen(
        [str(VENV_PY), str(SIM_DIR / 'sim_server.py')],
        cwd=str(REPO), env=_server_env(_base_env(tmp_path, http_port, udp_port),
                                       http_port, udp_port),
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    ))
    try:
        _wait_health(base, srv)
        assert _status(base)['transport_active'] is False

        for cycle in (1, 2):
            sd_log = tmp_path / f'sd_{cycle}.json'
            log_path = tmp_path / f'startjam_{cycle}.log'
            proc = proc_registry(_run_start_jam(tmp_path, http_port, udp_port, sd_log, log_path))
            # El guion arranca el cliente real; esperar al mensaje del cliente.
            assert _wait_for(proc, log_path, 'Jamming:'), \
                f'el cliente no arrancó (ciclo {cycle}):\n' + log_path.read_text()
            time.sleep(2.5)  # acumular bloques de audio
            assert proc.poll() is None, 'el cliente terminó antes de tiempo'
            assert _status(base)['transport_active'] is True

            rc = _ctrl_c(proc)
            assert rc == 0, f'cierre con Ctrl-C devolvió {rc}:\n' + log_path.read_text()
            # La sesión quedó liberada tras el cierre.
            assert _status(base)['transport_active'] is False

            obs = _analyze_sd_log(sd_log)
            assert obs['captured'] > 0
            # Criterio mínimo de aceptación: ≥ 90 % de bloques con audio válido.
            assert obs['reproduced'] >= obs['captured'] * 0.9, obs
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()
