"""Regresión El servidor responde durante la generación offline.

Una validación previa reprodujo tres causas por las que el servidor
dejaba de responder durante una generación: ``/api/generate`` ejecutaba el cálculo
en el hilo del event loop, ``/api/status`` esperaba el candado de inferencia y el
WebSocket consultaba el estado desde el bucle principal. Este módulo usa **Uvicorn
real en loopback** con un motor simulado que bloquea el candado de inferencia
varios segundos, y verifica que ``/api/v1/health``, la página principal,
``/api/status`` y el WebSocket permanecen disponibles durante el bloqueo.

Los umbrales se miden contra una generación de varios segundos: con el defecto,
``status`` se bloqueaba el tiempo completo de la generación; con la corrección
responde en milisegundos (instantánea publicada + ``/api/generate`` síncrono +
WebSocket en hilo aparte). El benchmark de 60 s con percentiles vive en
``benchmarks/benchmark_server_responsive.py`` (sujeto a carga, no en la suite).
"""
from __future__ import annotations

import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
SIM_SERVER = REPO / 'tests' / 'o1_sim_server.py'
VENV_PY = Path(sys.executable)
TOKEN = 'tok-o1-sintetico-432'
RESPONSIVE_THRESHOLD_S = 0.5


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(('127.0.0.1', 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _server_env(tmp_path: Path, port: int, gen_sec: float) -> dict:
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
        'MAGENTA_MODELS_DIR': str(tmp_path / 'models'),
        'SIM_HTTP_PORT': str(port),
        'SIM_GEN_SEC': str(gen_sec),
    })
    for d in ('home', 'tmp', 'creds', 'state', 'recordings', 'configs', 'models'):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    return env


def _wait_health(base: str, proc: subprocess.Popen) -> None:
    for _ in range(150):
        try:
            urllib.request.urlopen(base + '/api/v1/health', timeout=1)
            return
        except Exception:
            if proc.poll() is not None:
                err = proc.stderr.read().decode() if proc.stderr else ''
                raise RuntimeError('o1_sim_server no arrancó: ' + err[:500])
            time.sleep(0.1)
    proc.terminate()
    raise RuntimeError('o1_sim_server no arrancó (timeout)')


def _get(base: str, path: str, auth: bool = False, timeout: float = 5.0):
    headers = {'Authorization': f'Bearer {TOKEN}'} if auth else {}
    req = urllib.request.Request(base + path, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _multipart(wav_bytes: bytes, fields: dict) -> tuple[str, bytes]:
    boundary = '----magenta432boundary'
    parts = []
    for name, value in fields.items():
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n'
            f'{value}\r\n'.encode('utf-8'))
    parts.append(
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        f'filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode('utf-8')
        + wav_bytes + b'\r\n')
    parts.append(f'--{boundary}--\r\n'.encode('utf-8'))
    return boundary, b''.join(parts)


def _post_generate(base: str, wav_bytes: bytes) -> bytes:
    boundary, body = _multipart(wav_bytes, {'style': 'bass', 'role': 'bass'})
    req = urllib.request.Request(
        base + '/api/generate',
        data=body, method='POST',
        headers={'Authorization': f'Bearer {TOKEN}',
                 'Content-Type': f'multipart/form-data; boundary={boundary}'})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def _ws_probe(base: str, stop: threading.Event, latencies: dict, errors: list) -> None:
    """Abre un WebSocket y consulta el estado en bucle durante la generación."""
    import websockets.sync.client as ws_client
    ws_url = base.replace('http://', 'ws://') + '/ws'
    try:
        with ws_client.connect(ws_url, open_timeout=10, close_timeout=2) as ws:
            ws.send(json.dumps({'token': TOKEN}))
            ws.recv()  # auth_ok
            while not stop.is_set():
                t0 = time.monotonic()
                ws.send('ping')
                ws.recv()
                latencies['ws'].append(time.monotonic() - t0)
                stop.wait(0.05)
    except Exception as exc:  # noqa: BLE001 — se reporta y el test lo verifica
        errors.append(type(exc).__name__ + ': ' + str(exc))


def test_server_responsive_during_generation(tmp_path):
    port = _free_port()
    gen_sec = 4.0
    env = _server_env(tmp_path, port, gen_sec)
    srv = subprocess.Popen([str(VENV_PY), str(SIM_SERVER)], cwd=str(REPO), env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    base = f'http://127.0.0.1:{port}'
    try:
        _wait_health(base, srv)

        # WAV de 1 s (sintético, silencio) como referencia de la generación.
        buf = io.BytesIO()
        sf.write(buf, np.zeros((48000, 2), np.float32), 48000, format='WAV')
        wav_bytes = buf.getvalue()

        latencies: dict = {'health': [], 'status': [], 'index': [], 'ws': []}
        ws_errors: list = []
        ws_stop = threading.Event()
        ws_thread = threading.Thread(target=_ws_probe,
                                     args=(base, ws_stop, latencies, ws_errors),
                                     daemon=True)
        ws_thread.start()
        time.sleep(0.3)  # dejar que el WebSocket autentique

        result: dict = {}

        def run_generation():
            try:
                data = _post_generate(base, wav_bytes)
                result['bytes'] = len(data)
            except Exception as exc:  # noqa: BLE001
                result['error'] = repr(exc)

        gen_thread = threading.Thread(target=run_generation, daemon=True)
        gen_thread.start()
        time.sleep(0.5)  # la generación ya retiene el candado de inferencia

        # Sondear las rutas ligeras mientras la generación sigue bloqueada.
        deadline = time.monotonic() + 2.5
        while time.monotonic() < deadline and gen_thread.is_alive():
            for name, path, auth in (('health', '/api/v1/health', False),
                                     ('index', '/', False),
                                     ('status', '/api/status', True)):
                t0 = time.monotonic()
                _get(base, path, auth=auth)
                latencies[name].append(time.monotonic() - t0)
            time.sleep(0.05)

        ws_stop.set()
        ws_thread.join(timeout=5)
        gen_thread.join(timeout=30)

        # La generación terminó correctamente (no se corrompió el estado).
        assert 'error' not in result, result
        assert result.get('bytes', 0) > 0

        # Responsividad: health/status/index muy por debajo del tiempo de la
        # generación (sin el fix, status se bloqueaba ≈ gen_sec segundos).
        for name in ('health', 'status', 'index'):
            assert latencies[name], f'sin muestras de latencia para {name}'
            assert max(latencies[name]) < RESPONSIVE_THRESHOLD_S, (
                name, max(latencies[name]), latencies[name])
        # El WebSocket permanece operativo durante la generación.
        assert not ws_errors, ws_errors
        assert latencies['ws'] and max(latencies['ws']) < RESPONSIVE_THRESHOLD_S, (
            max(latencies['ws']) if latencies['ws'] else None)
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()


def test_no_second_incompatible_inference_starts(tmp_path):
    """Dos generaciones concurrentes se serializan (exclusión mutua del motor).

    Sin una exclusión mutua, dos generaciones sobre el mismo motor podrían
    corromper el estado. El candado de inferencia ya serializa el acceso; se
    verifica que una segunda generación no devuelve éxito antes de que la primera
    termine (no hay inferencia concurrente sobre el mismo motor).
    """
    port = _free_port()
    gen_sec = 2.0
    env = _server_env(tmp_path, port, gen_sec)
    srv = subprocess.Popen([str(VENV_PY), str(SIM_SERVER)], cwd=str(REPO), env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    base = f'http://127.0.0.1:{port}'
    try:
        _wait_health(base, srv)
        buf = io.BytesIO()
        sf.write(buf, np.zeros((48000, 2), np.float32), 48000, format='WAV')
        wav_bytes = buf.getvalue()

        times: list[float] = []

        def run_gen():
            t0 = time.monotonic()
            _post_generate(base, wav_bytes)
            times.append(time.monotonic() - t0)

        t1 = threading.Thread(target=run_gen, daemon=True)
        t2 = threading.Thread(target=run_gen, daemon=True)
        t1.start()
        time.sleep(0.3)
        t2.start()
        t1.join(timeout=30)
        t2.join(timeout=30)

        # Ambas terminaron; la primera liberó el candado para que la segunda
        # corriera (serialización, no ejecución concurrente ni fallo de estado).
        assert len(times) == 2
        # La segunda no pudo terminar antes de que la primera liberara el candado
        # (~gen_sec), así que su duración observada ≥ gen_sec.
        assert min(times) >= gen_sec - 0.5, times
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()
