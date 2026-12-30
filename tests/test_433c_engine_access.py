"""Acceso al motor.

Cubre la coordinación de acceso al intérprete TFLite compartido por la demo, la
sesión en vivo y la generación offline:

- Con sesión viva, una generación incompatible responde 409 estructurado
  **antes** de tocar el audio (la sesión no se silencia).
- Demo y generación no pueden entrar simultáneamente a TFLite; el conflicto
  interactivo responde 409 en ambos órdenes.
- La admisión de generaciones está acotada antes de ocupar hilos; con más
  de 40 pedidos el grupo de hilos de control no se agota.
- La decisión y la reserva son atómicas (no hay carrera entre comprobar
  disponibilidad y usar el motor); un contador de inferencias simultáneas nunca
  supera 1.

Los tests unitarios usan el ``SessionManager`` en proceso; los de integración usan
Uvicorn real + motor simulado (``tests/engine_access_sim.py``) y, para, el
cliente musical real con transporte UDP v3 y dispositivo simulado.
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
SIM_SERVER = REPO / 'tests' / 'engine_access_sim.py'
CLIENT_SIM_DIR = REPO / 'tests' / 'client_sim'
VENV_PY = Path(sys.executable)
TOKEN = 'tok-433c-sintetico'

# --------------------------------------------------------------------------- #
# Helpers de red / HTTP
# --------------------------------------------------------------------------- #


def _free_port(kind: str = 'tcp') -> int:
    socktype = socket.SOCK_STREAM if kind == 'tcp' else socket.SOCK_DGRAM
    s = socket.socket(socket.AF_INET, socktype)
    s.bind(('127.0.0.1', 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _server_env(tmp_path: Path, http_port: int, udp_port: int,
                gen_sec: float = 2.0, echo_ms: float = 5.0,
                max_generations: int | None = None) -> dict:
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
        'MAGENTA_AUDIO_PORT': str(udp_port),
        'SIM_HTTP_PORT': str(http_port),
        'SIM_GEN_SEC': str(gen_sec),
        'SIM_ECHO_DELAY_MS': str(echo_ms),
    })
    if max_generations is not None:
        env['MAGENTA_MAX_CONCURRENT_GENERATIONS'] = str(max_generations)
    for d in ('home', 'tmp', 'creds', 'state', 'recordings', 'configs', 'models'):
        (tmp_path / d).mkdir(parents=True, exist_ok=True)
    return env


def _start_server(tmp_path, http_port, udp_port, gen_sec=2.0, echo_ms=5.0,
                  max_generations=None) -> subprocess.Popen:
    env = _server_env(tmp_path, http_port, udp_port, gen_sec, echo_ms, max_generations)
    return subprocess.Popen([str(VENV_PY), str(SIM_SERVER)], cwd=str(REPO), env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _wait_health(base: str, proc: subprocess.Popen) -> None:
    for _ in range(150):
        try:
            urllib.request.urlopen(base + '/api/v1/health', timeout=1)
            return
        except Exception:
            if proc.poll() is not None:
                err = proc.stderr.read().decode() if proc.stderr else ''
                raise RuntimeError('engine_access_sim no arrancó: ' + err[:500])
            time.sleep(0.1)
    proc.terminate()
    raise RuntimeError('engine_access_sim no arrancó (timeout)')


def _status(base: str) -> dict:
    req = urllib.request.Request(base + '/api/status',
                                 headers={'Authorization': 'Bearer ' + TOKEN})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode('utf-8'))


def _counters(base: str) -> dict:
    req = urllib.request.Request(base + '/_sim/counters',
                                 headers={'Authorization': 'Bearer ' + TOKEN})
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read().decode('utf-8'))


def _wav_bytes(n_samples: int = 4800) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros((n_samples, 2), np.float32), 48000, format='WAV')
    return buf.getvalue()


def _multipart(wav_bytes: bytes) -> tuple[str, bytes]:
    boundary = '----433cboundary'
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
        f'filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n'.encode('utf-8')
        + wav_bytes + b'\r\n',
        f'--{boundary}--\r\n'.encode('utf-8'),
    ]
    return boundary, b''.join(parts)


def _post_generate(base: str, wav_bytes: bytes) -> tuple[int, bytes]:
    boundary, body = _multipart(wav_bytes)
    req = urllib.request.Request(
        base + '/api/generate', data=body, method='POST',
        headers={'Authorization': f'Bearer {TOKEN}',
                 'Content-Type': f'multipart/form-data; boundary={boundary}'})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _stop(proc: subprocess.Popen) -> None:
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


# --------------------------------------------------------------------------- #
# Tests unitarios (SessionManager en proceso, deterministas)
# --------------------------------------------------------------------------- #


def _fake_engine(record: list) -> object:
    class Eng:
        cfg_scales = {'musiccoca': 1.0, 'audio': 1.0, 'role': 1.0}

        def generate(self, **kwargs):
            record.append('generate')
            return object(), None

    return Eng()


def test_generate_rejects_live_session_atomically(monkeypatch):
    """Con sesión viva, la generación interactiva no toca el motor."""
    import server.app as app_module
    mgr = app_module.manager
    calls: list = []
    monkeypatch.setattr(mgr, 'engine', _fake_engine(calls))
    mgr.session = object()  # sesión viva simulada
    from server.generation_errors import LiveSessionActiveError
    try:
        with pytest.raises(LiveSessionActiveError) as exc:
            mgr.generate_offline_audio(np.zeros((1920, 2), np.float32), require_idle=True)
        assert exc.value.code == 'live_session_active'
        assert exc.value.http_status == 409
        assert calls == []  # el motor nunca se usó
    finally:
        mgr.session = None


def test_generate_rejects_demo_atomically(monkeypatch):
    """Con la demo en curso, la generación interactiva no toca el motor."""
    import server.app as app_module
    mgr = app_module.manager
    calls: list = []
    monkeypatch.setattr(mgr, 'engine', _fake_engine(calls))
    mgr._demo_running = True
    from server.generation_errors import DemoActiveError
    try:
        with pytest.raises(DemoActiveError) as exc:
            mgr.generate_offline_audio(np.zeros((1920, 2), np.float32), require_idle=True)
        assert exc.value.code == 'demo_active'
        assert calls == []
    finally:
        mgr._demo_running = False


def test_background_generation_is_not_rejected_by_session(monkeypatch):
    """Un trabajo ya admitido (require_idle=False) se serializa, no se rechaza."""
    import server.app as app_module
    mgr = app_module.manager
    calls: list = []
    monkeypatch.setattr(mgr, 'engine', _fake_engine(calls))
    mgr.session = object()
    try:
        mgr.generate_offline_audio(np.zeros((1920, 2), np.float32), require_idle=False)
        assert calls == ['generate']
    finally:
        mgr.session = None


def test_begin_demo_rejects_when_generation_holds_lock():
    """la demo no empieza si el motor está ocupado."""
    import server.app as app_module
    mgr = app_module.manager
    acquired = threading.Event()
    release = threading.Event()

    def hold():
        mgr._lock.acquire()
        acquired.set()
        release.wait(5)
        mgr._lock.release()

    t = threading.Thread(target=hold)
    t.start()
    acquired.wait(5)
    try:
        result = mgr.begin_demo()
        assert result['status'] == 'busy'
        assert result['error'] == 'offline_generation_active'
    finally:
        release.set()
        t.join(5)


def test_generation_slot_is_bounded():
    """El semáforo de admisión rechaza más allá del límite."""
    import server.app as app_module
    mgr = app_module.manager
    # Agotar todas las plazas.
    acquired = 0
    while mgr.acquire_generation_slot():
        acquired += 1
    assert acquired >= 1
    assert not mgr.acquire_generation_slot()  # sin plazas -> 429
    for _ in range(acquired):
        mgr.release_generation_slot()
    assert mgr.acquire_generation_slot()  # devuelta -> vuelve a admitir
    mgr.release_generation_slot()


# --------------------------------------------------------------------------- #
# Integración HTTP (Uvicorn real + motor simulado)
# --------------------------------------------------------------------------- #


def test_generate_during_live_session_returns_409_and_keeps_session(tmp_path, proc_registry):
    """end-to-end: transporte real + motor simulado; 409 sin silenciar."""
    http_port, udp_port = _free_port('tcp'), _free_port('udp')
    base = f'http://127.0.0.1:{http_port}'
    srv = proc_registry(_start_server(tmp_path, http_port, udp_port, gen_sec=2.0))
    try:
        _wait_health(base, srv)

        # Cliente musical real (dispositivo sounddevice simulado).
        sd_log = tmp_path / 'sd.json'
        cli_env = dict(os.environ)
        cli_env.update({
            'PATH': os.environ.get('PATH', '/usr/bin:/bin'),
            'HOME': str(tmp_path / 'home'),
            'PYTHONPATH': str(CLIENT_SIM_DIR),
            'SIM_SD_LOG': str(sd_log),
            'MAGENTA_AUTH_TOKEN': TOKEN,
        })
        cli = proc_registry(subprocess.Popen(
            [str(VENV_PY), '-m', 'client.audio_client',
             '--server', '127.0.0.1', '--port', str(udp_port),
             '--http-port', str(http_port), '--prompt', 'bass', '--role', 'bass'],
            cwd=str(REPO), env=cli_env,
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True))
        # Esperar a que la sesión quede activa y a que el cliente ya envíe tramas.
        frames_before = 0
        for _ in range(150):
            st = _status(base)
            if st.get('transport_active'):
                frames_before = st.get('audio', {}).get('frames_in', 0)
                if frames_before > 0:
                    break
            time.sleep(0.1)
        assert _status(base)['transport_active'] is True
        assert frames_before > 0

        # La generación interactiva se rechaza con 409 estructurado.
        status, body = _post_generate(base, _wav_bytes())
        assert status == 409, (status, body)
        assert json.loads(body)['error'] == 'live_session_active'

        # La sesión sigue viva y las tramas siguen llegando (continuidad). Espera
        # determinista: sondear hasta que el contador crezca o vencer.
        frames_after = frames_before
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            st = _status(base)
            assert st['transport_active'] is True
            frames_after = st.get('audio', {}).get('frames_in', 0)
            if frames_after > frames_before:
                break
            time.sleep(0.1)
        assert frames_after > frames_before

        # Cierre limpio del cliente: reproduce audio y libera la sesión.
        from tests.proc_cleanup import terminate_process
        cli.send_signal(2)  # SIGINT
        try:
            rc = cli.wait(timeout=15)
        except subprocess.TimeoutExpired:
            rc = terminate_process(cli)
        assert rc in (0, -2), (rc, (cli.stderr.read() if cli.stderr else '')[:500])
        entries = json.loads(sd_log.read_text())
        assert any(e['rms_out'] > 0.05 for e in entries)
    finally:
        _stop(srv)


def _start_demo(base: str, wav_bytes: bytes) -> dict:
    boundary, body = _multipart(wav_bytes)
    req = urllib.request.Request(
        base + '/api/demo/start?style=bass&role=bass', data=body, method='POST',
        headers={'Authorization': f'Bearer {TOKEN}',
                 'Content-Type': f'multipart/form-data; boundary={boundary}'})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


def _demo_conflict_status(base: str, wav_bytes: bytes) -> int | None:
    boundary, body = _multipart(wav_bytes)
    req = urllib.request.Request(
        base + '/api/demo/start?style=bass&role=bass', data=body, method='POST',
        headers={'Authorization': f'Bearer {TOKEN}',
                 'Content-Type': f'multipart/form-data; boundary={boundary}'})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            r.read()
        return None
    except urllib.error.HTTPError as e:
        return e.code


def _wait_demo_idle(base: str, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        req = urllib.request.Request(base + '/api/demo/status',
                                     headers={'Authorization': f'Bearer {TOKEN}'})
        with urllib.request.urlopen(req, timeout=5) as r:
            s = json.loads(r.read())
        if s.get('status') in ('done', 'error', 'cancelled'):
            return
        time.sleep(0.1)
    raise AssertionError('la demo no terminó a tiempo')


def test_demo_generation_conflict_both_orders(tmp_path, proc_registry):
    """Demo y generación se excluyen mutuamente (409 en ambos órdenes)."""
    http_port, udp_port = _free_port('tcp'), _free_port('udp')
    base = f'http://127.0.0.1:{http_port}'
    srv = proc_registry(_start_server(tmp_path, http_port, udp_port, gen_sec=2.0))
    try:
        _wait_health(base, srv)
        demo_wav = _wav_bytes(48000 * 4)  # 4 s de demo (reloj real)

        # Orden 1: demo en curso -> generación rechazada (409).
        demo_resp = _start_demo(base, demo_wav)
        assert demo_resp.get('status') == 'running', demo_resp
        status, body = _post_generate(base, _wav_bytes())
        assert status == 409, (status, body)
        assert json.loads(body)['error'] == 'demo_active'
        _wait_demo_idle(base)

        # Orden 2: generación en curso -> demo rechazada (409).
        gen_done: dict = {}

        def run_gen():
            gen_done['status'], gen_done['body'] = _post_generate(base, _wav_bytes())

        t = threading.Thread(target=run_gen, daemon=True)
        t.start()
        time.sleep(0.3)  # la generación ya retiene el candado
        try:
            demo_conflict = _demo_conflict_status(base, demo_wav)
        finally:
            t.join(30)
        assert demo_conflict == 409, demo_conflict
        # La generación que corría terminó con éxito (200).
        assert gen_done.get('status') == 200, gen_done
    finally:
        _stop(srv)


def test_more_than_40_generations_do_not_exhaust_threads(tmp_path, proc_registry):
    """Con >40 pedidos, la admisión acotada rechaza exceso y health responde."""
    http_port, udp_port = _free_port('tcp'), _free_port('udp')
    base = f'http://127.0.0.1:{http_port}'
    # 4 plazas de generación y 1 s por generación: rápido y determinista.
    srv = proc_registry(_start_server(tmp_path, http_port, udp_port, gen_sec=1.0,
                                      max_generations=4))
    try:
        _wait_health(base, srv)
        wav = _wav_bytes()
        results: list[tuple[int, ...]] = []

        def post_one():
            results.append(_post_generate(base, wav)[0])

        threads = [threading.Thread(target=post_one, daemon=True) for _ in range(41)]
        for t in threads:
            t.start()
        # Mientras llega la ráfaga, medir la salud del plano de control.
        t0 = time.monotonic()
        _status(base)
        health_latency = time.monotonic() - t0
        for t in threads:
            t.join(60)

        statuses = [r for r in results]
        assert len(statuses) == 41
        # El exceso se rechaza con 429 (admisión acotada), no se bloquea.
        assert 429 in statuses
        assert health_latency < 0.5, health_latency
        # Ninguna generación falló con un 500 (solo 200/429 admisibles aquí).
        assert all(s in (200, 429) for s in statuses), statuses
    finally:
        _stop(srv)


def test_no_concurrent_inference(tmp_path, proc_registry):
    """Dos generaciones concurrentes nunca entran a la vez al motor.

    Una validación previa detectó que ``test_no_second_incompatible_inference_starts``
    pasaba igual sin candado. Aquí el motor simulado cuenta las inferencias
    simultáneas (``max_active``): debe ser 1, no 2.
    """
    http_port, udp_port = _free_port('tcp'), _free_port('udp')
    base = f'http://127.0.0.1:{http_port}'
    srv = proc_registry(_start_server(tmp_path, http_port, udp_port, gen_sec=1.0))
    try:
        _wait_health(base, srv)
        wav = _wav_bytes()
        results: list[int] = []

        def post_one():
            results.append(_post_generate(base, wav)[0])

        t1 = threading.Thread(target=post_one, daemon=True)
        t2 = threading.Thread(target=post_one, daemon=True)
        t1.start()
        time.sleep(0.2)
        t2.start()
        t1.join(30)
        t2.join(30)

        assert results == [200, 200], results
        assert _counters(base)['max_active'] == 1, _counters(base)
    finally:
        _stop(srv)


def test_analyze_does_not_block_event_loop(tmp_path, proc_registry):
    """/api/analyze corre fuera del event loop (WebSocket responde)."""
    import websockets.sync.client as ws_client

    http_port, udp_port = _free_port('tcp'), _free_port('udp')
    base = f'http://127.0.0.1:{http_port}'
    env = _server_env(tmp_path, http_port, udp_port, gen_sec=0.5)
    env['SIM_ANALYZE_SEC'] = '2.0'  # análisis lento simulado
    srv = proc_registry(subprocess.Popen([str(VENV_PY), str(SIM_SERVER)],
                                         cwd=str(REPO), env=env,
                                         stdout=subprocess.DEVNULL,
                                         stderr=subprocess.PIPE))
    try:
        _wait_health(base, srv)
        boundary, body = _multipart(_wav_bytes(48000))  # 1 s

        # WebSocket: midir la latencia de un round-trip durante el análisis.
        ws_latencies: list[float] = []
        ws_stop = threading.Event()
        ws_errors: list[str] = []

        def ws_probe():
            ws_url = base.replace('http://', 'ws://') + '/ws'
            try:
                with ws_client.connect(ws_url, open_timeout=10, close_timeout=2) as ws:
                    ws.send(json.dumps({'token': TOKEN}))
                    ws.recv()  # auth_ok
                    while not ws_stop.is_set():
                        t0 = time.monotonic()
                        ws.send('ping')
                        ws.recv()
                        ws_latencies.append(time.monotonic() - t0)
                        ws_stop.wait(0.05)
            except Exception as exc:  # noqa: BLE001
                ws_errors.append(type(exc).__name__ + ': ' + str(exc))

        ws_thread = threading.Thread(target=ws_probe, daemon=True)
        ws_thread.start()
        time.sleep(0.3)

        # Disparar el análisis lento (bloquea 2 s dentro de to_thread).
        analyze_done: dict = {}

        def run_analyze():
            req = urllib.request.Request(
                base + '/api/analyze', data=body, method='POST',
                headers={'Authorization': f'Bearer {TOKEN}',
                         'Content-Type': f'multipart/form-data; boundary={boundary}'})
            try:
                with urllib.request.urlopen(req, timeout=20) as r:
                    analyze_done['status'] = r.status
            except urllib.error.HTTPError as e:
                analyze_done['status'] = e.code

        at = threading.Thread(target=run_analyze, daemon=True)
        at.start()
        at.join(20)

        ws_stop.set()
        ws_thread.join(timeout=5)

        assert analyze_done.get('status') == 200, analyze_done
        assert not ws_errors, ws_errors
        assert ws_latencies, 'sin muestras de latencia del WebSocket'
        assert max(ws_latencies) < 0.5, max(ws_latencies)
    finally:
        _stop(srv)
