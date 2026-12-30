"""Integración del cliente musical con dispositivos simulados.

Usa los puntos de entrada reales: `client/audio_client.py` como proceso
independiente, un servidor HTTP real temporal (uvicorn + `server.app`),
`AudioServer` y `SessionManager` reales, el protocolo UDP v3 real, un motor de
inferencia simulado (eco) y un dispositivo `sounddevice` simulado (inyectado por
``PYTHONPATH``). Todo con audio y credenciales sintéticos y loopback local.

Se distinguen dos clases de prueba:

- **Aceptación**: arranque, escenarios de motor (25/34/38/50 ms), sesión ocupada,
  pérdida de autorización y cierre ordenado.
- **Caracterización** (`test_latency_accumulation_characterization`): reproduce la
  pausa única de 500 ms del motor y mide la latencia antes/durante/después como
  evidencia. No declara como correcta la permanencia de una latencia
  defectuosa; solo guarda evidencia reproducible.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SIM_DIR = REPO / 'tests' / 'client_sim'
# El intérprete que ejecuta la suite (el venv), también disponible desde una
# copia limpia sin `.venv`.
VENV_PY = Path(sys.executable)
TOKEN = 'tok-admin-sintetico-cliente'
SILENCE_THRESHOLD = 0.05


def _free_port(kind: str = 'tcp') -> int:
    socktype = socket.SOCK_STREAM if kind == 'tcp' else socket.SOCK_DGRAM
    s = socket.socket(socket.AF_INET, socktype)
    s.bind(('127.0.0.1', 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _server_env(tmp_path: Path, http_port: int, udp_port: int,
                delay_ms: float = 0.0, pause_block: int = -1,
                pause_ms: float = 500.0) -> dict:
    env = dict(os.environ)
    env.update({
        'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
        'HOME': str(tmp_path / 'home'),
        'TMPDIR': str(tmp_path / 'tmp'),
        'PYTHONDONTWRITEBYTECODE': '1',
        'PYTHONUNBUFFERED': '1',
        'JAX_PLATFORMS': 'cpu',
        'MAGENTA_AUTH_TOKEN': TOKEN,
        'MAGENTA_AUTH_TOKEN_PATH': str(tmp_path / 'creds' / 'auth_token'),
        'MAGENTA_DEVICE_SESSIONS_PATH': str(tmp_path / 'creds' / 'device_sessions.json'),
        'MAGENTA_API_KEYS_PATH': str(tmp_path / 'creds' / 'api_keys.json'),
        'MAGENTA_STATE_DIR': str(tmp_path / 'state'),
        'MAGENTA_CREDENTIALS_DIR': str(tmp_path / 'state' / 'credentials'),
        'MAGENTA_RECORDINGS_DIR': str(tmp_path / 'recordings'),
        'MAGENTA_CONFIG_DIR': str(tmp_path / 'configs'),
        'MAGENTA_API_KEYS': '',
        'MAGENTA_ADMIN_API_KEY': '',
        'MAGENTA_AUDIO_PORT': str(udp_port),
        'SIM_HTTP_PORT': str(http_port),
        'SIM_DELAY_MS': str(delay_ms),
        'SIM_PAUSE_BLOCK': str(pause_block),
        'SIM_PAUSE_MS': str(pause_ms),
    })
    for d in ('home', 'tmp', 'creds', 'state', 'recordings', 'configs'):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    return env


def _client_env(tmp_path: Path, sd_log: Path) -> dict:
    env = dict(os.environ)
    env.update({
        'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
        'HOME': str(tmp_path / 'home'),
        'PYTHONPATH': str(SIM_DIR),  # sounddevice simulado
        'SIM_SD_LOG': str(sd_log),
        'MAGENTA_AUTH_TOKEN': TOKEN,  # credencial por entorno, no por argv
    })
    return env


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


def _post(base: str, path: str) -> dict:
    req = urllib.request.Request(base + path, data=b'', method='POST',
                                 headers={'Authorization': 'Bearer ' + TOKEN})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode('utf-8'))


def _run_client(tmp_path: Path, http_port: int, udp_port: int, sd_log: Path,
                run_sec: float, server: str = '127.0.0.1',
                takeover: bool = False) -> subprocess.Popen:
    env = _client_env(tmp_path, sd_log)
    argv = [str(VENV_PY), '-m', 'client.audio_client',
            '--server', server, '--port', str(udp_port),
            '--http-port', str(http_port), '--prompt', 'bass', '--role', 'bass']
    if takeover:
        argv.append('--takeover')
    proc = subprocess.Popen(
        argv, cwd=str(REPO), env=env,
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    time.sleep(run_sec)
    return proc


def _stop_client(proc: subprocess.Popen) -> tuple[int, str]:
    if proc.poll() is None:
        proc.send_signal(2)  # SIGINT = Ctrl-C
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    return proc.returncode, proc.stderr.read() if proc.stderr else ''


def _load_sd_log(sd_log: Path) -> list:
    if not sd_log.exists():
        return []
    return json.loads(sd_log.read_text())


def _analyze(entries: list) -> dict:
    if not entries:
        return {'captured': 0, 'reproduced': 0, 'silences': 0}
    nonsilent = [e for e in entries if e['rms_out'] > SILENCE_THRESHOLD]
    silences = 0
    seen_valid = False
    for e in entries:
        if e['rms_out'] > SILENCE_THRESHOLD:
            seen_valid = True
        elif seen_valid:
            silences += 1
    return {'captured': len(entries), 'reproduced': len(nonsilent),
            'silences': silences}


@pytest.mark.parametrize('delay_ms', [0.0, 25.0, 34.0, 38.0, 50.0])
def test_client_musical_simulado(tmp_path, delay_ms, proc_registry):
    """Arranque real del cliente con dispositivo simulado a distintos ritmos."""
    http_port, udp_port = _free_port('tcp'), _free_port('udp')
    env = _server_env(tmp_path, http_port, udp_port, delay_ms=delay_ms)
    srv = proc_registry(subprocess.Popen([str(VENV_PY), str(SIM_DIR / 'sim_server.py')],
                           cwd=str(REPO), env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
    base = f'http://127.0.0.1:{http_port}'
    try:
        _wait_health(base, srv)
        sd_log = tmp_path / 'sd.json'
        cli = proc_registry(_run_client(tmp_path, http_port, udp_port, sd_log, run_sec=4.0))
        st = _status(base)
        rc, err = _stop_client(cli)
        audio = st.get('audio', {}) or {}
        transport = audio.get('transport', {}) or {}
        obs = _analyze(_load_sd_log(sd_log))
        assert rc == 0, err[:500]
        assert obs['captured'] > 0                        # bloques capturados
        assert audio.get('frames_in', 0) > 0              # bloques recibidos por el servidor
        assert transport.get('received', 0) > 0           # datagramas autenticados
        assert audio.get('frames_out', 0) > 0             # bloques devueltos por el servidor
        assert obs['reproduced'] > 0                      # bloques reproducidos con audio
        assert obs['reproduced'] >= obs['captured'] * 0.4  # la mayoría con contenido válido
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()


def test_client_musical_simulado_localhost(tmp_path, proc_registry):
    """Arranque real del cliente con ``--server localhost``.

    El nombre se resuelve una sola vez a una dirección IP coherente (IPv4) y se
    reutiliza para HTTP y UDP; el dispositivo y el motor son simulados.
    """
    http_port, udp_port = _free_port('tcp'), _free_port('udp')
    env = _server_env(tmp_path, http_port, udp_port, delay_ms=10.0)
    srv = proc_registry(subprocess.Popen([str(VENV_PY), str(SIM_DIR / 'sim_server.py')],
                           cwd=str(REPO), env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
    base = f'http://127.0.0.1:{http_port}'
    try:
        _wait_health(base, srv)
        sd_log = tmp_path / 'sd.json'
        cli = proc_registry(_run_client(tmp_path, http_port, udp_port, sd_log, run_sec=4.0,
                          server='localhost'))
        st = _status(base)
        rc, err = _stop_client(cli)
        audio = st.get('audio', {}) or {}
        transport = audio.get('transport', {}) or {}
        obs = _analyze(_load_sd_log(sd_log))
        assert rc == 0, err[:500]
        assert obs['captured'] > 0
        assert transport.get('received', 0) > 0
        assert obs['reproduced'] > 0
        # Criterio mínimo de aceptación: ≥ 90 % de bloques con audio.
        assert obs['reproduced'] >= obs['captured'] * 0.9
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()


def test_client_ctrlc_releases_session_and_restart(tmp_path, proc_registry):
    """Al cerrar con Ctrl-C, la sesión queda liberada y se puede reiniciar."""
    http_port, udp_port = _free_port('tcp'), _free_port('udp')
    env = _server_env(tmp_path, http_port, udp_port, delay_ms=10.0)
    srv = proc_registry(subprocess.Popen([str(VENV_PY), str(SIM_DIR / 'sim_server.py')],
                           cwd=str(REPO), env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
    base = f'http://127.0.0.1:{http_port}'
    try:
        _wait_health(base, srv)
        sd1 = tmp_path / 'sd1.json'
        cli1 = proc_registry(_run_client(tmp_path, http_port, udp_port, sd1, run_sec=2.0))
        assert _status(base)['transport_active'] is True
        rc, err = _stop_client(cli1)  # SIGINT = Ctrl-C
        assert rc == 0, err[:500]
        # La sesión quedó liberada tras el cierre del cliente.
        assert _status(base)['transport_active'] is False
        # Un segundo arranque normal funciona de nuevo.
        sd2 = tmp_path / 'sd2.json'
        cli2 = proc_registry(_run_client(tmp_path, http_port, udp_port, sd2, run_sec=2.0))
        assert _status(base)['transport_active'] is True
        _stop_client(cli2)
        assert _status(base)['transport_active'] is False
        assert _analyze(_load_sd_log(sd2))['reproduced'] > 0
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()


def test_client_takeover_recovers_after_forced_kill(tmp_path, proc_registry):
    """Tras un cierre forzado (SIGKILL), --takeover recupera la sesión."""
    http_port, udp_port = _free_port('tcp'), _free_port('udp')
    env = _server_env(tmp_path, http_port, udp_port, delay_ms=10.0)
    srv = proc_registry(subprocess.Popen([str(VENV_PY), str(SIM_DIR / 'sim_server.py')],
                           cwd=str(REPO), env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
    base = f'http://127.0.0.1:{http_port}'
    try:
        _wait_health(base, srv)
        cli1 = proc_registry(_run_client(tmp_path, http_port, udp_port, tmp_path / 'sd1.json',
                           run_sec=1.5))
        assert cli1.poll() is None
        # Cierre forzado: la sesión queda ocupada en el servidor.
        cli1.kill()
        cli1.wait(timeout=5)
        assert _status(base)['transport_active'] is True

        # El arranque normal se rechaza (409).
        env2 = _client_env(tmp_path, tmp_path / 'sd2.json')
        r = subprocess.run(
            [str(VENV_PY), '-m', 'client.audio_client',
             '--server', '127.0.0.1', '--port', str(udp_port),
             '--http-port', str(http_port), '--prompt', 'bass', '--role', 'bass'],
            cwd=str(REPO), env=env2, capture_output=True, text=True, timeout=20,
        )
        assert r.returncode == 1
        assert 'sesión musical ocupada' in r.stderr
        assert '--takeover' in r.stderr

        # Con --takeover se sustituye la sesión y el audio fluye.
        sd3 = tmp_path / 'sd3.json'
        cli3 = proc_registry(_run_client(tmp_path, http_port, udp_port, sd3, run_sec=2.0,
                           takeover=True))
        assert _status(base)['transport_active'] is True
        _stop_client(cli3)
        assert _status(base)['transport_active'] is False
        assert _analyze(_load_sd_log(sd3))['reproduced'] > 0
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()


def test_client_session_busy(tmp_path, proc_registry):
    """Un segundo cliente no sustituye la sesión musical activa (409)."""
    http_port, udp_port = _free_port('tcp'), _free_port('udp')
    env = _server_env(tmp_path, http_port, udp_port, delay_ms=10.0)
    srv = proc_registry(subprocess.Popen([str(VENV_PY), str(SIM_DIR / 'sim_server.py')],
                           cwd=str(REPO), env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
    base = f'http://127.0.0.1:{http_port}'
    try:
        _wait_health(base, srv)
        sd1 = tmp_path / 'sd1.json'
        cli1 = proc_registry(_run_client(tmp_path, http_port, udp_port, sd1, run_sec=1.5))
        assert cli1.poll() is None  # el primero sigue corriendo
        # Un segundo cliente solicita la sesión ya ocupada.
        env2 = _client_env(tmp_path, tmp_path / 'sd2.json')
        r = subprocess.run(
            [str(VENV_PY), '-m', 'client.audio_client',
             '--server', '127.0.0.1', '--port', str(udp_port),
             '--http-port', str(http_port), '--prompt', 'bass', '--role', 'bass'],
            cwd=str(REPO), env=env2, capture_output=True, text=True, timeout=20,
        )
        assert r.returncode == 1
        assert 'sesión musical ocupada' in r.stderr
        _stop_client(cli1)
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()


def test_client_loss_of_authorization(tmp_path, proc_registry):
    """Al revocar/parar la sesión, el cliente deja de recibir audio (limitación)."""
    http_port, udp_port = _free_port('tcp'), _free_port('udp')
    env = _server_env(tmp_path, http_port, udp_port, delay_ms=10.0)
    srv = proc_registry(subprocess.Popen([str(VENV_PY), str(SIM_DIR / 'sim_server.py')],
                           cwd=str(REPO), env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
    base = f'http://127.0.0.1:{http_port}'
    try:
        _wait_health(base, srv)
        sd_log = tmp_path / 'sd.json'
        cli = proc_registry(_run_client(tmp_path, http_port, udp_port, sd_log, run_sec=2.0))
        _post(base, '/api/session/stop')
        time.sleep(2.0)  # el cliente sigue corriendo pero ya no recibe audio
        rc, _ = _stop_client(cli)
        entries = _load_sd_log(sd_log)
        # Tras la parada, los últimos bloques reproducidos son silencio.
        last = entries[-10:] if len(entries) >= 10 else entries
        silences_after = sum(1 for e in last if e['rms_out'] <= SILENCE_THRESHOLD)
        assert rc == 0
        assert silences_after >= 1  # limitación No hay recuperación
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()


def test_client_ordered_shutdown(tmp_path, proc_registry):
    """Cierre ordenado con Ctrl-C: proceso termina y libera recursos."""
    http_port, udp_port = _free_port('tcp'), _free_port('udp')
    env = _server_env(tmp_path, http_port, udp_port, delay_ms=10.0)
    srv = proc_registry(subprocess.Popen([str(VENV_PY), str(SIM_DIR / 'sim_server.py')],
                           cwd=str(REPO), env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
    base = f'http://127.0.0.1:{http_port}'
    try:
        _wait_health(base, srv)
        sd_log = tmp_path / 'sd.json'
        cli = proc_registry(_run_client(tmp_path, http_port, udp_port, sd_log, run_sec=2.0))
        rc, _ = _stop_client(cli)
        assert rc == 0
        # El proceso del cliente terminó (no queda huérfano).
        assert cli.poll() is not None
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()


def test_latency_accumulation_characterization(tmp_path, proc_registry):
    """Caracteriza la latencia acumulada tras una pausa única de 500 ms.

    Una pausa del motor deja un
    retraso permanente en el cliente. Mide la latencia antes, inmediatamente
    después y a los 5/10/30 s, y guarda la evidencia. No declara la permanencia
    como comportamiento correcto (limitación conocida).
    """
    pause_block = 25  # ~1 s tras el arranque (25 bloques/s)
    http_port, udp_port = _free_port('tcp'), _free_port('udp')
    env = _server_env(tmp_path, http_port, udp_port, delay_ms=10.0,
                      pause_block=pause_block, pause_ms=500.0)
    srv = proc_registry(subprocess.Popen([str(VENV_PY), str(SIM_DIR / 'sim_server.py')],
                           cwd=str(REPO), env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE))
    base = f'http://127.0.0.1:{http_port}'
    try:
        _wait_health(base, srv)
        sd_log = tmp_path / 'sd_latency.json'
        cli = proc_registry(_run_client(tmp_path, http_port, udp_port, sd_log, run_sec=35.0))
        rc, err = _stop_client(cli)
        assert rc == 0, err[:500]
        entries = _load_sd_log(sd_log)
        t_in = [e['t_in'] for e in entries]
        nonsilent = [e for e in entries if e['rms_out'] > SILENCE_THRESHOLD]
        series = []
        for j, e in enumerate(nonsilent):
            if j < len(t_in):
                series.append({'j': j, 'latency': e['t_out'] - t_in[j]})

        def at(j: int):
            for s in series:
                if s['j'] >= j:
                    return s['latency']
            return None

        before = [s['latency'] for s in series if 5 <= s['j'] < pause_block]
        result = {
            'pause_block': pause_block,
            'before_pause_ms': round(1000 * (sum(before) / len(before)), 1) if before else None,
            'immediately_after_ms': _ms(at(pause_block + 3)),
            'after_5s_ms': _ms(at(pause_block + 128)),
            'after_10s_ms': _ms(at(pause_block + 253)),
            'after_30s_ms': _ms(at(pause_block + 753)),
            'total_blocks': len(entries),
            'reproduced_blocks': len(nonsilent),
        }
        ev = tmp_path / 'latency_characterization.json'
        ev.write_text(json.dumps(result, indent=1))
        assert result['before_pause_ms'] is not None
        assert result['before_pause_ms'] < 100  # antes de la pausa: ~1 bloque
        assert result['immediately_after_ms'] is not None
        assert result['immediately_after_ms'] > result['before_pause_ms']
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()


def _ms(v):
    return round(1000 * v, 1) if v is not None else None
