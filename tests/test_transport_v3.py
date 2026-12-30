"""Tests específicos del transporte v3 y del ciclo de vida de sesiones.

Cubren: autenticación bidireccional, integridad, aislamiento entre sesiones,
estabilidad del destino de retorno, protección contra repetición, compatibilidad
con reordenamiento legítimo, ciclo de vida (inicio, reconexión autorizada,
revocación/cierre) y una prueba completa de integración que ejercita los puntos
de entrada reales del servidor HTTP y de ``AudioServer`` en un entorno aislado.

Todo usa datos sintéticos, credenciales sintéticas y loopback local.
"""
from __future__ import annotations

import socket
import time

import numpy as np
import pytest

from audio.constants import FRAME_SAMPLES
from server.audio_server import AudioServer
from transport import packet
from transport.channel import AudioChannel
from transport.credentials import (TransportCredentials,
                                   derive_direction_keys,
                                   generate_transport_credentials)


class EchoManager:
    """Motor simulado determinista: devuelve la entrada (eco), estéreo."""

    def process_chunk(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 1:
            frame = np.stack([frame, frame], axis=-1)
        return np.ascontiguousarray(frame, dtype=np.float32)


def _frame() -> np.ndarray:
    t = np.arange(FRAME_SAMPLES) / 48000
    x = (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    return np.stack([x, x], axis=1)


def _creds() -> TransportCredentials:
    return generate_transport_credentials()


def _channel_pair(creds: TransportCredentials, role_srv: str = 'server'):
    """Devuelve (canal_servidor, canal_cliente) vinculados a la misma identidad."""
    srv = AudioChannel(local_port=0, role=role_srv, stream_id=creds.stream_id,
                       session_key=creds.session_key)
    cli = AudioChannel(local_port=0, remote_host='127.0.0.1',
                       remote_port=srv.bound_port, role='client',
                       stream_id=creds.stream_id, session_key=creds.session_key)
    return srv, cli


def _raw_frag(creds: TransportCredentials, frame_id: int, payload: bytes,
              frag_index: int = 0, frag_total: int = 1) -> bytes:
    return packet.pack_fragment_v3(
        payload, stream_id=creds.stream_id,
        direction=packet.DIR_CLIENT_TO_SERVER, frame_id=frame_id,
        frag_index=frag_index, frag_total=frag_total, timestamp=0,
        direction_key=creds.client_key)


# ------------------------------------------------------------------ credenciales
def test_credentials_derive_separated_direction_keys():
    creds = _creds()
    c2s, s2c = derive_direction_keys(creds.session_key)
    assert len(c2s) == 32 and len(s2c) == 32
    assert c2s != s2c


def test_credentials_roundtrip_hex_dict():
    creds = _creds()
    d = creds.to_dict()
    assert d['version'] == 3
    assert len(d['stream_id']) == 16  # 64 bits en hex
    assert len(d['session_key']) == 64  # 256 bits en hex
    assert TransportCredentials.from_dict(d) == creds


def test_credentials_reject_bad_key_length():
    with pytest.raises(ValueError):
        TransportCredentials(stream_id=1, session_key=b'\x00' * 31)


# --------------------------------------------------------- autenticación e integridad
def test_bidirectional_authentication():
    """El cliente autentica el audio saliente (servidor→cliente) y viceversa."""
    creds = _creds()
    srv, cli = _channel_pair(creds)
    x = _frame()
    cli.send_frame(x)
    y = srv.recv_frame_frag(timeout=1.0, plc='silence')
    assert y is not None  # servidor autenticó cliente→servidor
    srv.send_frame(y)     # servidor firma servidor→cliente
    z = cli.recv_frame_frag(timeout=1.0, plc='silence')
    assert z is not None  # cliente autenticó servidor→cliente
    assert np.abs(x - z).max() <= 1 / 32768 + 1e-6
    srv.close()
    cli.close()


def test_reject_unauthenticated_datagram():
    """Un emisor sin la clave correcta no entrega tramas ni fija el par."""
    creds = _creds()
    srv = AudioChannel(local_port=0, role='server', stream_id=creds.stream_id,
                       session_key=creds.session_key)
    wrong = TransportCredentials(stream_id=creds.stream_id, session_key=b'\x11' * 32)
    attacker = AudioChannel(local_port=0, remote_host='127.0.0.1',
                            remote_port=srv.bound_port, role='client',
                            stream_id=wrong.stream_id, session_key=wrong.session_key)
    attacker.send_frame(_frame())
    time.sleep(0.1)
    out = srv.recv_frame_frag(timeout=0.2, plc='silence')
    assert out is None
    assert srv.remote is None
    assert srv.stats['invalid'] >= 1
    srv.close()
    attacker.close()


def test_reject_wrong_stream_id():
    """Identidad de flujo incorrecta se rechaza como no autorizada."""
    creds = _creds()
    srv = AudioChannel(local_port=0, role='server', stream_id=creds.stream_id,
                       session_key=creds.session_key)
    other = TransportCredentials(stream_id=creds.stream_id ^ 0xDEAD,
                                 session_key=creds.session_key)
    attacker = AudioChannel(local_port=0, remote_host='127.0.0.1',
                            remote_port=srv.bound_port, role='client',
                            stream_id=other.stream_id, session_key=other.session_key)
    attacker.send_frame(_frame())
    time.sleep(0.1)
    srv.recv_frame_frag(timeout=0.2, plc='silence')
    assert srv.stats['unauthorized'] >= 1
    assert srv.remote is None
    srv.close()
    attacker.close()


def test_tampered_payload_rejected():
    """Un mensaje modificado (integridad) no supera la etiqueta HMAC."""
    creds = _creds()
    srv, cli = _channel_pair(creds)
    x = _frame()
    cli.send_frame(x)
    # Recibir el datagrama crudo y reenviarlo modificado.
    raw, _ = srv._sock.recvfrom(65535)
    bad = bytearray(raw)
    bad[-1] ^= 0x01  # alterar la carga
    intruder = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    intruder.sendto(bytes(bad), ('127.0.0.1', srv.bound_port))
    time.sleep(0.1)
    out = srv.recv_frame_frag(timeout=0.2, plc='silence')
    assert out is None
    assert srv.stats['invalid'] >= 1
    srv.close()
    cli.close()
    intruder.close()


# ------------------------------------------------------- aislamiento y estabilidad
def test_sessions_are_isolated():
    """Dos sesiones con claves distintas no interfieren entre sí."""
    creds1, creds2 = _creds(), _creds()
    srv = AudioChannel(local_port=0, role='server', stream_id=creds1.stream_id,
                       session_key=creds1.session_key)
    attacker = AudioChannel(local_port=0, remote_host='127.0.0.1',
                            remote_port=srv.bound_port, role='client',
                            stream_id=creds2.stream_id, session_key=creds2.session_key)
    legit = AudioChannel(local_port=0, remote_host='127.0.0.1',
                         remote_port=srv.bound_port, role='client',
                         stream_id=creds1.stream_id, session_key=creds1.session_key)
    attacker.send_frame(_frame())
    time.sleep(0.1)
    legit.send_frame(_frame())
    out = srv.recv_frame_frag(timeout=1.0, plc='silence')
    assert out is not None  # solo el legítimo entrega
    assert srv.stats['invalid'] >= 1  # el atacante fue rechazado
    srv.close()
    attacker.close()
    legit.close()


def test_return_destination_stable():
    """Un segundo emisor (aun con la clave válida) no reasigna el destino."""
    creds = _creds()
    srv, cli = _channel_pair(creds)
    cli.send_frame(_frame())
    srv.recv_frame_frag(timeout=1.0, plc='silence')
    peer = srv.remote
    assert peer is not None
    other = AudioChannel(local_port=0, remote_host='127.0.0.1',
                         remote_port=srv.bound_port, role='client',
                         stream_id=creds.stream_id, session_key=creds.session_key)
    other.send_frame(_frame())
    time.sleep(0.1)
    srv.recv_frame_frag(timeout=0.2, plc='silence')
    assert srv.remote == peer
    assert srv.stats['unauthorized'] >= 1
    srv.close()
    cli.close()
    other.close()


def test_rejected_traffic_has_no_side_effects():
    """Tráfico rechazado no cambia estado, contadores de entrega ni el par."""
    creds = _creds()
    srv = AudioChannel(local_port=0, role='server', stream_id=creds.stream_id,
                       session_key=creds.session_key)
    wrong = _creds()
    attacker = AudioChannel(local_port=0, remote_host='127.0.0.1',
                            remote_port=srv.bound_port, role='client',
                            stream_id=wrong.stream_id, session_key=wrong.session_key)
    attacker.send_frame(_frame())
    time.sleep(0.1)
    srv.recv_frame_frag(timeout=0.2, plc='silence')
    assert srv.stats['received'] == 0
    assert srv.stats_frag['frames'] == 0
    assert srv._frame_buf == {}
    assert srv.remote is None
    srv.close()
    attacker.close()


# ------------------------------------------------------- repetición y reordenamiento
def test_replayed_fragments_dropped():
    """Un datagrama autenticado ya consumido se descarta (protección de repetición)."""
    creds = _creds()
    srv, cli = _channel_pair(creds)
    x = _frame()
    cli.send_frame(x)
    out = srv.recv_frame_frag(timeout=1.0, plc='silence')
    assert out is not None
    assert srv._frame_next == 1
    # Reenviar el frame_id 0 exacto (mismo origen, misma clave): repetición.
    cli._seq = 0
    cli._timestamp = 0
    cli.send_frame(x)
    time.sleep(0.1)
    out2 = srv.recv_frame_frag(timeout=0.2, plc='silence')
    assert out2 is None
    assert srv.stats['late'] >= 1
    srv.close()
    cli.close()


def test_reordering_tolerated():
    """Fragmentos fuera de orden se reensamblan correctamente."""
    creds = _creds()
    srv = AudioChannel(local_port=0, role='server', stream_id=creds.stream_id,
                       session_key=creds.session_key)
    x = _frame()
    payload = packet.float32_to_int16_bytes(x)
    maxp = packet.MAX_PAYLOAD_V3
    n = (len(payload) + maxp - 1) // maxp
    frags = [_raw_frag(creds, 0, payload[i * maxp:(i + 1) * maxp], i, n)
             for i in range(n)]
    raw = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for d in reversed(frags):  # en orden inverso
        raw.sendto(d, ('127.0.0.1', srv.bound_port))
    out = srv.recv_frame_frag(timeout=1.0, plc='silence')
    assert out is not None
    assert np.abs(x - out).max() <= 1 / 32768 + 1e-6
    srv.close()
    raw.close()


# ------------------------------------------------------------------ ciclo de vida
def test_reconnect_renews_identity_and_resets_counters():
    """La reconexión autorizada invalida la generación anterior y reinicia contadores."""
    creds1, creds2 = _creds(), _creds()
    srv = AudioChannel(local_port=0, role='server', stream_id=creds1.stream_id,
                       session_key=creds1.session_key)
    cli1 = AudioChannel(local_port=0, remote_host='127.0.0.1',
                        remote_port=srv.bound_port, role='client',
                        stream_id=creds1.stream_id, session_key=creds1.session_key)
    x = _frame()
    cli1.send_frame(x)
    srv.recv_frame_frag(timeout=1.0, plc='silence')
    assert srv._frame_next == 1
    # Reconexión: nueva identidad, contadores y buffers reiniciados.
    srv.bind_session(creds2.stream_id, creds2.session_key, role='server')
    assert srv._frame_next == 0
    assert srv._frame_buf == {}
    assert srv.remote is None
    # La generación anterior queda invalidada. Se confirma con una espera
    # condicionada acotada (sin pausa temporal arbitraria): se drena el socket
    # hasta observar que los datagramas de la generación anterior fueron
    # rechazados (``invalid``/``unauthorized``) sin entregar ninguna trama, o
    # hasta agotar el tiempo límite.
    cli1.send_frame(x)
    deadline = time.monotonic() + 2.0
    rejected = False
    while time.monotonic() < deadline:
        out = srv.recv_frame_frag(timeout=0.05, plc='silence')
        assert out is None, 'la generación anterior no debe entregar tramas'
        if srv.stats['invalid'] >= 1 or srv.stats['unauthorized'] >= 1:
            rejected = True
            break
    assert rejected, 'no se observó el rechazo de la generación anterior'
    assert srv.remote is None
    # La nueva generación arranca desde frame_id 0.
    cli2 = AudioChannel(local_port=0, remote_host='127.0.0.1',
                        remote_port=srv.bound_port, role='client',
                        stream_id=creds2.stream_id, session_key=creds2.session_key)
    cli2.send_frame(x)
    out = srv.recv_frame_frag(timeout=1.0, plc='silence')
    assert out is not None
    assert srv._frame_next == 1
    srv.close()
    cli1.close()
    cli2.close()


def test_audioserver_reconnect_drains_queues_and_renews():
    """``AudioServer.reconnect`` renueva identidad y limpia colas/estado.

    Introduce elementos reales en ambas colas antes de reconectar para verificar
    que el vaciado efectivamente ocurre (la versión previa no ponía nada en las
    colas y no comprobaba lo que su nombre declara).
    """
    creds1, creds2 = _creds(), _creds()
    srv = AudioServer(EchoManager(), port=0, stream_id=creds1.stream_id,
                      session_key=creds1.session_key)
    gen1 = srv.channel.generation
    x = _frame()
    # Poblar las colas de forma determinista (sin depender del worker).
    srv._put_in(gen1, x)
    srv._put_out(gen1, x)
    assert srv._in_q.qsize() == 1
    assert srv._out_q.qsize() == 1
    srv.reconnect(creds2.stream_id, creds2.session_key)
    assert srv.stream_id == creds2.stream_id
    assert srv.stats['reconnects'] == 1
    assert srv.channel._frame_next == 0
    # Las colas quedaron vacías y la generación avanzó.
    assert srv._in_q.qsize() == 0
    assert srv._out_q.qsize() == 0
    assert srv.channel.generation > gen1
    srv.stop()


def test_stop_releases_resources_and_invalidates_transport():
    """El cierre libera hilos, socket y referencias de transporte."""
    creds = _creds()
    srv = AudioServer(EchoManager(), port=0, stream_id=creds.stream_id,
                      session_key=creds.session_key)
    srv.start()
    assert all(t.is_alive() for t in srv._threads)
    srv.stop()
    assert not any(t.is_alive() for t in srv._threads)
    # El canal sigue vinculado pero el hilo ya no procesa; close libera socket.
    srv.channel.close()
    with pytest.raises(OSError):
        srv.channel._sock.recvfrom(1)


# --------------------------------------------------------- integración HTTP + UDP
class _FakeWaveform:
    def __init__(self, samples: np.ndarray):
        self.samples = samples
        self.num_samples = samples.shape[0]


class _FakeSession:
    def __init__(self):
        self.reset_calls = 0

    def process(self, chunk: np.ndarray) -> _FakeWaveform:
        return _FakeWaveform(np.ascontiguousarray(chunk, dtype=np.float32))

    def reset(self) -> None:
        self.reset_calls += 1


class _FakeEngine:
    cfg_scales = {'musiccoca': 1.0, 'audio': 1.0, 'role': 1.0}

    def __init__(self):
        self.new_session_calls = 0

    def new_session(self, **kwargs) -> _FakeSession:
        self.new_session_calls += 1
        return _FakeSession()


@pytest.fixture
def app_with_fake_engine():
    """Inyecta un motor simulado en el `SessionManager` real y aísla el puerto UDP."""
    import server.app as app_module
    manager = app_module.manager
    prev_engine = manager.engine
    prev_port = manager.audio_port
    prev_session = manager.session
    prev_info = manager.session_info
    prev_transport = manager._transport
    prev_audio = manager.audio_server
    manager.engine = _FakeEngine()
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
        manager.engine = prev_engine
        manager.audio_port = prev_port
        manager.session = prev_session
        manager.session_info = prev_info
        manager._transport = prev_transport
        manager.audio_server = prev_audio


def test_full_http_udp_journey(app_with_fake_engine, admin_headers):
    """Recorrido completo: HTTP auth → sesión → transporte v3 → eco → reconexión → cierre."""
    from fastapi.testclient import TestClient
    app_module = app_with_fake_engine
    manager = app_module.manager
    client = TestClient(app_module.app)

    # 1. Autenticación HTTP sintética + solicitud de sesión.
    resp = client.post('/api/session/start', headers=admin_headers, json={})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body['status'] == 'started'
    creds = TransportCredentials.from_dict(body['transport'])
    assert manager.audio_server is not None
    udp_port = manager.audio_server.bound_port
    assert udp_port > 0

    # 3. Obtención de identidad de transporte y envío de audio sintético.
    cli = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=udp_port,
                       role='client', stream_id=creds.stream_id,
                       session_key=creds.session_key)
    x = _frame()
    cli.send_frame(x)

    # 5-6. Procesamiento con motor simulado y validación del resultado.
    out = cli.recv_frame_frag(timeout=3.0, plc='silence')
    assert out is not None
    assert np.abs(x - out).max() <= 1 / 32768 + 1e-6

    # 7. Reconexión autorizada.
    resp2 = client.post('/api/session/reconnect', headers=admin_headers)
    assert resp2.status_code == 200, resp2.text
    body2 = resp2.json()
    assert body2['status'] == 'reconnected'
    creds2 = TransportCredentials.from_dict(body2['transport'])
    assert creds2.stream_id != creds.stream_id
    # El contexto musical se conserva (misma sesión de motor, sin recargar).
    assert manager.engine.new_session_calls == 1

    # La generación anterior queda invalidada.
    cli_old = cli
    cli_old.send_frame(x)
    time.sleep(0.1)
    assert cli_old.recv_frame_frag(timeout=0.3, plc='silence') is None

    # 8. Continuación con la nueva generación.
    cli2 = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=udp_port,
                        role='client', stream_id=creds2.stream_id,
                        session_key=creds2.session_key)
    cli2.send_frame(x)
    out2 = cli2.recv_frame_frag(timeout=3.0, plc='silence')
    assert out2 is not None
    assert np.abs(x - out2).max() <= 1 / 32768 + 1e-6

    # 9. Cierre.
    resp3 = client.post('/api/session/stop', headers=admin_headers)
    assert resp3.status_code == 200
    assert manager.audio_server is None
    assert manager._transport is None
    cli.close()
    cli_old.close()
    cli2.close()


def test_session_requires_model_loaded(app_with_fake_engine, admin_headers):
    """Sin motor cargado, el inicio de sesión falla controladamente."""
    from fastapi.testclient import TestClient
    app_module = app_with_fake_engine
    manager = app_module.manager
    manager.engine = None
    client = TestClient(app_module.app)
    resp = client.post('/api/session/start', headers=admin_headers, json={})
    assert resp.status_code == 200
    assert resp.json()['status'] == 'error'
    assert resp.json()['error'] == 'model_not_loaded'
