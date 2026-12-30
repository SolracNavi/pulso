"""Pruebas de ciclo de vida de sesión: sesión ocupada, descarga del modelo y parada.

Usan el servidor HTTP real (``TestClient`` de FastAPI) con un motor simulado y
un cliente de transporte real en loopback, en un entorno temporal aislado.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from audio.constants import FRAME_SAMPLES
from transport.channel import AudioChannel
from transport.credentials import TransportCredentials


class _Waveform:
    def __init__(self, samples: np.ndarray):
        self.samples = samples
        self.num_samples = samples.shape[0]


class _SlowSession:
    def __init__(self, proc_ms: float):
        self.proc_ms = proc_ms

    def process(self, chunk: np.ndarray) -> _Waveform:
        if self.proc_ms:
            time.sleep(self.proc_ms / 1000.0)
        return _Waveform(np.ascontiguousarray(chunk, dtype=np.float32))

    def reset(self) -> None:
        pass


class _FakeEngine:
    cfg_scales = {'musiccoca': 1.0, 'audio': 1.0, 'role': 1.0}

    def __init__(self, proc_ms: float = 0.0):
        self.proc_ms = proc_ms
        self.new_session_calls = 0

    def new_session(self, **kwargs) -> _SlowSession:
        self.new_session_calls += 1
        return _SlowSession(self.proc_ms)


def _frame() -> np.ndarray:
    t = np.arange(FRAME_SAMPLES) / 48000
    x = (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    return np.stack([x, x], axis=1)


@pytest.fixture
def app_with_fake_engine():
    """Inyecta un motor simulado en el ``SessionManager`` real (puerto UDP efímero)."""
    import server.app as app_module
    manager = app_module.manager
    prev = (manager.engine, manager.audio_port, manager.session,
            manager.session_info, manager._transport, manager.audio_server)
    manager.engine = _FakeEngine(0.0)
    manager.audio_port = 0
    manager.session = None
    manager.session_info = {}
    manager._transport = None
    if manager.audio_server is not None:
        manager.audio_server.stop()
        manager.audio_server = None
    try:
        yield app_module
    finally:
        if manager.audio_server is not None:
            manager.audio_server.stop()
            manager.audio_server = None
        (manager.engine, manager.audio_port, manager.session,
         manager.session_info, manager._transport, manager.audio_server) = prev


def _start(app_module, client, headers, takeover: bool = False):
    return client.post('/api/session/start', headers=headers,
                       json={'takeover': takeover})


# ----------------------------------------------------------------------------
def test_start_on_active_session_returns_409_and_preserves_transport(
        app_with_fake_engine, admin_headers):
    """Pulsar «Iniciar» con una sesión musical activa devuelve 409 y no la sustituye."""
    from fastapi.testclient import TestClient
    app_module = app_with_fake_engine
    manager = app_module.manager
    client = TestClient(app_module.app)

    r1 = _start(app_module, client, admin_headers)
    assert r1.status_code == 200, r1.text
    creds1 = TransportCredentials.from_dict(r1.json()['transport'])
    srv_ref = manager.audio_server
    port = srv_ref.bound_port
    gen_before = manager.audio_server.channel.generation

    # Una segunda pulsación accidental: 409, transporte preservado.
    r2 = _start(app_module, client, admin_headers)
    assert r2.status_code == 409, r2.text
    assert 'activa' in r2.json()['detail']
    assert manager.audio_server is srv_ref
    assert manager.audio_server.channel.generation == gen_before
    # No se creó un motor/sesión nuevo innecesario.
    assert manager.engine.new_session_calls == 1
    # El transporte original sigue operativo.
    cli = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                       role='client', stream_id=creds1.stream_id,
                       session_key=creds1.session_key)
    cli.send_frame(_frame())
    out = cli.recv_frame_frag(timeout=3.0, plc='silence')
    assert out is not None
    cli.close()
    client.post('/api/session/stop', headers=admin_headers)


def test_takeover_replaces_transport_and_invalidates_old(
        app_with_fake_engine, admin_headers):
    """La sustitución autorizada (``takeover``) renueva el transporte de forma ordenada."""
    from fastapi.testclient import TestClient
    app_module = app_with_fake_engine
    manager = app_module.manager
    client = TestClient(app_module.app)

    r1 = _start(app_module, client, admin_headers)
    creds1 = TransportCredentials.from_dict(r1.json()['transport'])
    port = manager.audio_server.bound_port
    r2 = _start(app_module, client, admin_headers, takeover=True)
    assert r2.status_code == 200, r2.text
    creds2 = TransportCredentials.from_dict(r2.json()['transport'])
    assert creds2.stream_id != creds1.stream_id
    # El motor no se recargó (se conserva el objeto de sesión del motor).
    assert manager.engine.new_session_calls == 2  # una por start (no reutiliza start->reconnect)
    cli = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                       role='client', stream_id=creds2.stream_id,
                       session_key=creds2.session_key)
    cli.send_frame(_frame())
    out = cli.recv_frame_frag(timeout=3.0, plc='silence')
    assert out is not None
    cli.close()
    client.post('/api/session/stop', headers=admin_headers)


# ----------------------------------------------------------------------------
def test_unload_stops_transport(app_with_fake_engine, admin_headers):
    """Descargar el modelo con sesión activa cierra previamente el transporte de audio."""
    from fastapi.testclient import TestClient
    app_module = app_with_fake_engine
    manager = app_module.manager
    client = TestClient(app_module.app)

    _start(app_module, client, admin_headers)
    assert manager.audio_server is not None
    asrv = manager.audio_server
    r = client.post('/api/model/unload', headers=admin_headers)
    assert r.status_code == 200, r.text
    # El transporte se invalidó y liberó (hilos, socket) antes de completar.
    assert manager.audio_server is None
    assert manager._transport is None
    assert not any(t.is_alive() for t in asrv._threads)
    st = manager.status()
    assert st['transport_active'] is False
    assert manager.model_status == 'unloaded'


# ----------------------------------------------------------------------------
def test_stop_session_under_250ms_with_slow_motor(app_with_fake_engine, admin_headers):
    """Parada con motor simulado de 60 ms e inferencia en curso < 250 ms."""
    from fastapi.testclient import TestClient
    app_module = app_with_fake_engine
    manager = app_module.manager
    manager.engine = _FakeEngine(60.0)
    client = TestClient(app_module.app)

    r = _start(app_module, client, admin_headers)
    creds = TransportCredentials.from_dict(r.json()['transport'])
    port = manager.audio_server.bound_port
    cli = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                       role='client', stream_id=creds.stream_id,
                       session_key=creds.session_key)
    # Dejar una trama en vuelo (inferencia de 60 ms en curso).
    cli.send_frame(_frame())
    time.sleep(0.05)
    t0 = time.monotonic()
    resp = client.post('/api/session/stop', headers=admin_headers)
    dt = time.monotonic() - t0
    assert resp.status_code == 200
    assert dt < 0.25, f'parada lenta: {dt*1000:.0f} ms'
    assert manager.audio_server is None
    cli.close()


# ----------------------------------------------------------------------------
def test_stop_requires_matching_stream_id(app_with_fake_engine, admin_headers):
    """Un cliente no detiene una sesión que no sea la suya (identidad de flujo).

    La identidad de flujo (``stream_id``) identifica la sesión del cliente saliente
    pero no sustituye a la autorización: el servidor ignora la parada si el
    ``stream_id`` no coincide con la sesión vigente.
    """
    from fastapi.testclient import TestClient
    app_module = app_with_fake_engine
    manager = app_module.manager
    client = TestClient(app_module.app)

    r1 = _start(app_module, client, admin_headers)
    creds1 = TransportCredentials.from_dict(r1.json()['transport'])
    assert manager._transport.stream_id == creds1.stream_id

    # Una identidad que no coincide no detiene la sesión.
    wrong = f'{(creds1.stream_id ^ 1):016x}'
    r = client.post('/api/session/stop', headers=admin_headers,
                    json={'stream_id': wrong})
    assert r.status_code == 200, r.text
    assert r.json()['status'] == 'not_current'
    assert manager._transport is not None
    assert manager.audio_server is not None

    # La identidad correcta sí detiene la sesión.
    r = client.post('/api/session/stop', headers=admin_headers,
                    json={'stream_id': f'{creds1.stream_id:016x}'})
    assert r.status_code == 200, r.text
    assert r.json()['status'] == 'stopped'
    assert manager._transport is None
    assert manager.audio_server is None


def test_replaced_client_cannot_stop_new_session(app_with_fake_engine, admin_headers):
    """Un cliente sustituido que termina después no corta a la sesión nueva."""
    from fastapi.testclient import TestClient
    app_module = app_with_fake_engine
    manager = app_module.manager
    client = TestClient(app_module.app)

    r1 = _start(app_module, client, admin_headers)
    creds1 = TransportCredentials.from_dict(r1.json()['transport'])
    r2 = _start(app_module, client, admin_headers, takeover=True)
    creds2 = TransportCredentials.from_dict(r2.json()['transport'])
    assert creds2.stream_id != creds1.stream_id

    # El cliente viejo intenta cerrar su (ya sustituida) sesión: no corta la nueva.
    r = client.post('/api/session/stop', headers=admin_headers,
                    json={'stream_id': f'{creds1.stream_id:016x}'})
    assert r.json()['status'] == 'not_current'
    assert manager._transport is not None
    assert manager._transport.stream_id == creds2.stream_id
    assert manager.audio_server is not None

    # La sesión nueva sigue operativa.
    port = manager.audio_server.bound_port
    cli = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                       role='client', stream_id=creds2.stream_id,
                       session_key=creds2.session_key)
    cli.send_frame(_frame())
    assert cli.recv_frame_frag(timeout=3.0, plc='silence') is not None
    cli.close()

    # Cierre de la sesión nueva con su identidad.
    r = client.post('/api/session/stop', headers=admin_headers,
                    json={'stream_id': f'{creds2.stream_id:016x}'})
    assert r.json()['status'] == 'stopped'


def test_stop_session_without_stream_id_still_stops(app_with_fake_engine, admin_headers):
    """La parada administrativa (sin ``stream_id``) detiene la sesión vigente."""
    from fastapi.testclient import TestClient
    app_module = app_with_fake_engine
    client = TestClient(app_module.app)

    _start(app_module, client, admin_headers)
    r = client.post('/api/session/stop', headers=admin_headers)
    assert r.status_code == 200, r.text
    assert r.json()['status'] == 'stopped'
    assert app_module.manager._transport is None


def test_repeated_start_stop_unload_cycles_leave_no_residuals(
        app_with_fake_engine, admin_headers):
    """Ciclos de start/stop/unload/reconnect sin hilos ni sockets residuales."""
    from fastapi.testclient import TestClient
    app_module = app_with_fake_engine
    manager = app_module.manager
    client = TestClient(app_module.app)

    for _ in range(3):
        _start(app_module, client, admin_headers)
        client.post('/api/session/reconnect', headers=admin_headers)
        client.post('/api/session/stop', headers=admin_headers)
        _start(app_module, client, admin_headers)
        client.post('/api/model/unload', headers=admin_headers)
        manager.engine = _FakeEngine(0.0)  # volver a "cargar" el modelo simulado
    assert manager.audio_server is None
    assert manager._transport is None
    audio_threads = [t for t in __import__('threading').enumerate()
                     if t.name.startswith('audio-')]
    assert not audio_threads, f'hilos residuales: {[t.name for t in audio_threads]}'
