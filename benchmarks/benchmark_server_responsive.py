"""Benchmark Respuesta del servidor durante una generación larga.

Separado de la suite ordinaria (sujeto a la carga del sistema). Levanta un
servidor real (uvicorn + ``server.app``) con un motor simulado que bloquea el
candado de inferencia ``--gen-sec`` segundos y mide, durante ese bloqueo, la
latencia de ``/api/v1/health``, la página principal, ``/api/status`` y el
WebSocket. Imprime percentiles (p50/p95/p99/max) en milisegundos.

Uso:
    python benchmarks/benchmark_server_responsive.py [--gen-sec 60] [--port 7960]

El motor es simulado (no hay GPU ni pesos); el servidor, el plano de control y el
WebSocket son reales. Reproduce la medición de una validación previa
con la corrección integrada.
"""
from __future__ import annotations

import argparse
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import soundfile as sf

REPO = Path(__file__).resolve().parents[1]
SIM_SERVER = REPO / 'tests' / 'o1_sim_server.py'
VENV_PY = Path(sys.executable)
TOKEN = 'tok-bench-o1'


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(('127.0.0.1', 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _percentiles(samples: list[float]) -> dict:
    if not samples:
        return {'n': 0, 'p50_ms': None, 'p95_ms': None, 'p99_ms': None, 'max_ms': None}
    s = sorted(samples)
    n = len(s)

    def pct(p):
        return round(s[min(n - 1, int(n * p))] * 1000, 2)
    return {'n': n, 'p50_ms': pct(0.5), 'p95_ms': pct(0.95),
            'p99_ms': pct(0.99), 'max_ms': round(s[-1] * 1000, 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--gen-sec', type=float, default=60.0)
    ap.add_argument('--port', type=int, default=None)
    args = ap.parse_args()

    port = args.port or _free_port()
    tmp = Path(tempfile.mkdtemp(prefix='magenta-bench-o1-'))
    for d in ('home', 'tmp', 'creds', 'state', 'recordings', 'configs', 'models'):
        (tmp / d).mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.update({
        'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
        'HOME': str(tmp / 'home'), 'TMPDIR': str(tmp / 'tmp'),
        'PYTHONDONTWRITEBYTECODE': '1', 'JAX_PLATFORMS': 'cpu',
        'MAGENTA_AUTH_TOKEN': TOKEN,
        'MAGENTA_AUTH_TOKEN_PATH': str(tmp / 'creds' / 'auth_token'),
        'MAGENTA_DEVICE_SESSIONS_PATH': str(tmp / 'creds' / 'device_sessions.json'),
        'MAGENTA_API_KEYS_PATH': str(tmp / 'creds' / 'api_keys.json'),
        'MAGENTA_STATE_DIR': str(tmp / 'state'),
        'MAGENTA_CREDENTIALS_DIR': str(tmp / 'state' / 'credentials'),
        'MAGENTA_RECORDINGS_DIR': str(tmp / 'recordings'),
        'MAGENTA_CONFIG_DIR': str(tmp / 'configs'),
        'MAGENTA_MODELS_DIR': str(tmp / 'models'),
        'MAGENTA_API_KEYS': '', 'MAGENTA_ADMIN_API_KEY': '',
        'SIM_HTTP_PORT': str(port), 'SIM_GEN_SEC': str(args.gen_sec),
    })
    srv = subprocess.Popen([str(VENV_PY), str(SIM_SERVER)], cwd=str(REPO), env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    base = f'http://127.0.0.1:{port}'
    try:
        for _ in range(150):
            try:
                urllib.request.urlopen(base + '/api/v1/health', timeout=1)
                break
            except Exception:
                if srv.poll() is not None:
                    raise RuntimeError('sim_server no arrancó')
                time.sleep(0.1)

        buf = io.BytesIO()
        sf.write(buf, np.zeros((48000, 2), np.float32), 48000, format='WAV')
        wav_bytes = buf.getvalue()

        lat = {'health': [], 'status': [], 'index': [], 'ws': []}
        stop = threading.Event()

        def ws_probe():
            import websockets.sync.client as ws_client
            with ws_client.connect(base.replace('http', 'ws') + '/ws',
                                   open_timeout=10, close_timeout=2) as ws:
                ws.send(json.dumps({'token': TOKEN}))
                ws.recv()
                while not stop.is_set():
                    t0 = time.monotonic()
                    ws.send('ping')
                    ws.recv()
                    lat['ws'].append(time.monotonic() - t0)
                    stop.wait(0.05)

        threading.Thread(target=ws_probe, daemon=True).start()
        time.sleep(0.3)

        boundary = '----bench'
        body = (f'--{boundary}\r\nContent-Disposition: form-data; name="style"'
                f'\r\n\r\nbass\r\n'
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                f'filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode() \
            + wav_bytes + f'\r\n--{boundary}--\r\n'.encode()

        def gen():
            req = urllib.request.Request(
                base + '/api/generate', data=body, method='POST',
                headers={'Authorization': f'Bearer {TOKEN}',
                         'Content-Type': f'multipart/form-data; boundary={boundary}'})
            urllib.request.urlopen(req, timeout=args.gen_sec + 60).read()

        threading.Thread(target=gen, daemon=True).start()
        time.sleep(1.0)
        t0 = time.monotonic()
        while time.monotonic() - t0 < args.gen_sec - 2:
            for name, path, auth in (('health', '/api/v1/health', False),
                                     ('index', '/', False),
                                     ('status', '/api/status', True)):
                t = time.monotonic()
                req = urllib.request.Request(
                    base + path,
                    headers={'Authorization': f'Bearer {TOKEN}'} if auth else {})
                urllib.request.urlopen(req, timeout=5).read()
                lat[name].append(time.monotonic() - t)
            time.sleep(0.1)
        stop.set()
        time.sleep(0.5)

        out = {k: _percentiles(v) for k, v in lat.items()}
        print(json.dumps({'gen_sec': args.gen_sec, 'latencies': out},
                         indent=2, ensure_ascii=False))
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=5)
            except subprocess.TimeoutExpired:
                srv.kill()


if __name__ == '__main__':
    main()
