"""Tests de robustez del transporte UDP v3.

Cubren el receptor v3 fragmentado y autenticado: validación estructural
centralizada, verificación de etiqueta HMAC, gestión acotada de buffers/memoria,
recuperación ante entradas inválidas, continuidad del servicio y observabilidad.
Todo es local (loopback, puerto efímero) con audio sintético, credenciales
sintéticas y un motor simulado determinista: sin GPU, sin audio real, sin red
externa.

Los tests de unidad (white-box) ejercitan directamente las reglas del
reensamblado (``_accept_fragment``, ``_expire_frames``); los de integración usan
``AudioServer`` real y ``AudioChannel`` real en loopback, ambos vinculados a la
misma identidad de transporte v3.
"""
from __future__ import annotations

import socket
import time

import numpy as np
import pytest

from audio.constants import FRAME_SAMPLES
from server.audio_server import AudioServer
from transport import packet
from transport.channel import AudioChannel, MAX_PENDING_FRAMES
from transport.credentials import generate_transport_credentials


class EchoManager:
    """Motor simulado determinista: devuelve la entrada (eco), estéreo."""

    def __init__(self, proc_ms: float = 0.0):
        self.proc_ms = proc_ms

    def process_chunk(self, frame: np.ndarray) -> np.ndarray:
        if self.proc_ms:
            time.sleep(self.proc_ms / 1000.0)
        if frame.ndim == 1:
            frame = np.stack([frame, frame], axis=-1)
        return np.ascontiguousarray(frame, dtype=np.float32)


def _frame() -> np.ndarray:
    """Trama estéreo sintética (seno 220 Hz)."""
    t = np.arange(FRAME_SAMPLES) / 48000
    x = (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    return np.stack([x, x], axis=1)


def _creds():
    """Credenciales sintéticas de transporte (identidad + clave efímera)."""
    return generate_transport_credentials()


def _key(creds):
    """Clave de dirección cliente→servidor (firma el audio entrante)."""
    return creds.client_key


def _fragments(frame: np.ndarray, creds, frame_id: int,
               max_datagram: int = packet.MAX_DATAGRAM_BYTES) -> list[bytes]:
    payload = packet.float32_to_int16_bytes(frame)
    max_payload = (max_datagram - packet.HEADER_V3) & ~1
    n = (len(payload) + max_payload - 1) // max_payload
    return [packet.pack_fragment_v3(
        payload[i * max_payload:(i + 1) * max_payload],
        stream_id=creds.stream_id, direction=packet.DIR_CLIENT_TO_SERVER,
        frame_id=frame_id, frag_index=i, frag_total=n, timestamp=0,
        direction_key=creds.client_key) for i in range(n)]


def _frag_dict(frame_id: int, frag_index: int, frag_total: int,
               payload: bytes = b'\x00\x00', timestamp: int = 0) -> dict:
    return {'type': packet.TYPE_AUDIO, 'frame_id': frame_id, 'frag_index': frag_index,
            'frag_total': frag_total, 'timestamp': timestamp, 'payload': payload}


def _raw_v3(size_field: int, payload: bytes, *, stream_id: int = 1,
            direction: int = packet.DIR_CLIENT_TO_SERVER, frame_id: int = 0,
            frag_index: int = 0, frag_total: int = 1, timestamp: int = 0,
            type_: int = packet.TYPE_AUDIO,
            tag: bytes = b'\x00' * packet.AUTH_TAG_BYTES) -> bytes:
    """Construye un datagrama v3 con cabecera cruda y etiqueta arbitraria."""
    prefix = packet._HEADER_V3.pack(packet.MAGIC, packet.VERSION_3, type_,
                                    stream_id, direction, frame_id, frag_index,
                                    frag_total, timestamp, size_field)
    return prefix + tag + payload


# ------------------------------------------------------------------ 10.1 normal
def test_fragment_pack_unpack_roundtrip():
    creds = _creds()
    payload = b'\x01\x02' * 7  # 7 muestras int16
    d = packet.pack_fragment_v3(payload, stream_id=creds.stream_id,
                                direction=packet.DIR_CLIENT_TO_SERVER,
                                frame_id=3, frag_index=1, frag_total=4,
                                timestamp=12345, direction_key=creds.client_key)
    u = packet.unpack_fragment_v3(d, creds.client_key)
    assert u is not None
    assert u['stream_id'] == creds.stream_id
    assert u['direction'] == packet.DIR_CLIENT_TO_SERVER
    assert u['frame_id'] == 3
    assert u['frag_index'] == 1
    assert u['frag_total'] == 4
    assert u['timestamp'] == 12345
    assert u['payload'] == payload


def test_send_receive_preserves_audio():
    """Una trama viaja por loopback y conserva el audio (cuantización int16)."""
    creds = _creds()
    a = AudioChannel(local_port=0, role='server', stream_id=creds.stream_id,
                     session_key=creds.session_key)
    b = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=a.bound_port,
                     role='client', stream_id=creds.stream_id,
                     session_key=creds.session_key)
    x = _frame()
    b.send_frame(x)
    y = a.recv_frame_frag(timeout=1.0, plc='silence')
    assert y is not None
    assert y.shape == x.shape
    assert np.abs(x - y).max() <= 1 / 32768 + 1e-6
    a.close()
    b.close()


def test_normal_sequence_through_audioserver():
    """Secuencia normal de tramas: sin descartes, todo entregado al motor."""
    creds = _creds()
    srv = AudioServer(EchoManager(), port=0, stream_id=creds.stream_id,
                      session_key=creds.session_key)
    srv.start()
    port = srv.bound_port
    cli = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                       role='client', stream_id=creds.stream_id,
                       session_key=creds.session_key)
    n = 20
    for i in range(n):
        cli.send_frame(_frame())
        time.sleep(0.01)
    t0 = time.monotonic()
    while srv.stats['frames_in'] < n and time.monotonic() - t0 < 5:
        time.sleep(0.05)
    assert srv.stats['frames_in'] == n
    assert srv.stats['dropped_input'] == 0
    srv.stop()
    cli.close()


# -------------------------------------------------------------- 10.2 validación
def test_unpack_rejects_short_data():
    key = _key(_creds())
    assert packet.unpack_fragment_v3(b'\x00' * 10, key) is None
    assert packet.unpack_fragment_v3(b'', key) is None


def test_unpack_rejects_bad_magic_and_version():
    key = _key(_creds())
    good = packet.pack_fragment_v3(b'\x01\x02', stream_id=1,
                                   direction=packet.DIR_CLIENT_TO_SERVER,
                                   frame_id=0, frag_index=0, frag_total=1,
                                   timestamp=0, direction_key=key)
    bad_magic = bytearray(good)
    bad_magic[0] = 0xFF
    assert packet.unpack_fragment_v3(bytes(bad_magic), key) is None
    bad_ver = bytearray(good)
    bad_ver[2] = 9  # offset 2 = versión
    assert packet.unpack_fragment_v3(bytes(bad_ver), key) is None


def test_unpack_rejects_unknown_type():
    key = _key(_creds())
    good = bytearray(packet.pack_fragment_v3(
        b'\x01\x02', stream_id=1, direction=packet.DIR_CLIENT_TO_SERVER,
        frame_id=0, frag_index=0, frag_total=1, timestamp=0, direction_key=key))
    good[3] = 200  # type fuera de {0,1,2,3}
    assert packet.unpack_fragment_v3(bytes(good), key) is None


def test_unpack_rejects_bad_direction():
    key = _key(_creds())
    good = bytearray(packet.pack_fragment_v3(
        b'\x01\x02', stream_id=1, direction=packet.DIR_CLIENT_TO_SERVER,
        frame_id=0, frag_index=0, frag_total=1, timestamp=0, direction_key=key))
    good[12] = 9  # offset 12 = dirección
    assert packet.unpack_fragment_v3(bytes(good), key) is None


def test_unpack_rejects_bad_hmac():
    key = _key(_creds())
    good = bytearray(packet.pack_fragment_v3(
        b'\x01\x02', stream_id=1, direction=packet.DIR_CLIENT_TO_SERVER,
        frame_id=0, frag_index=0, frag_total=1, timestamp=0, direction_key=key))
    good[-1] ^= 1  # alterar un byte de la carga/etiqueta
    assert packet.unpack_fragment_v3(bytes(good), key) is None


def test_unpack_rejects_payload_size_mismatch():
    key = _key(_creds())
    # Declarado mayor que el resto real.
    assert packet.unpack_fragment_v3(_raw_v3(10, b'\x01\x02'), key) is None
    # Declarado menor que el resto real (carga sobrante).
    assert packet.unpack_fragment_v3(_raw_v3(2, b'\x01\x02\x03\x04'), key) is None


def test_unpack_rejects_odd_or_empty_payload():
    key = _key(_creds())
    assert packet.unpack_fragment_v3(_raw_v3(3, b'\x01\x02\x03'), key) is None  # impar
    assert packet.unpack_fragment_v3(_raw_v3(0, b''), key) is None  # vacío


def test_unpack_rejects_bad_frag_total_and_index():
    key = _key(_creds())
    # frag_total == 0
    assert packet.unpack_fragment_v3(
        _raw_v3(2, b'\x01\x02', frag_total=0), key) is None
    # frag_total > MAX_FRAGMENTS
    assert packet.unpack_fragment_v3(
        _raw_v3(2, b'\x01\x02', frag_total=packet.MAX_FRAGMENTS + 1), key) is None
    # frag_index >= frag_total
    assert packet.unpack_fragment_v3(
        _raw_v3(2, b'\x01\x02', frag_index=1, frag_total=1), key) is None


def test_unpack_accepts_valid_fragment():
    creds = _creds()
    d = packet.pack_fragment_v3(b'\x01\x02', stream_id=creds.stream_id,
                                direction=packet.DIR_CLIENT_TO_SERVER,
                                frame_id=7, frag_index=0, frag_total=1,
                                timestamp=0, direction_key=creds.client_key)
    assert packet.unpack_fragment_v3(d, creds.client_key) is not None


def test_invalid_datagram_does_not_change_remote():
    """Un datagrama inválido no debe reasignar el destino de audio."""
    creds = _creds()
    a = AudioChannel(local_port=0, role='server', stream_id=creds.stream_id,
                     session_key=creds.session_key)
    b = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=a.bound_port,
                     role='client', stream_id=creds.stream_id,
                     session_key=creds.session_key)
    b.send_frame(_frame())
    a.recv_frame_frag(timeout=1.0)
    peer = a.remote
    assert peer is not None
    intruder = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    intruder.sendto(b'\x01\x02\x03', ('127.0.0.1', a.bound_port))
    time.sleep(0.1)
    a.recv_frame_frag(timeout=0.05)
    assert a.remote == peer
    a.close()
    b.close()
    intruder.close()


# ------------------------------------------------------------- 10.3 recuperación
def test_malformed_datagram_does_not_stop_receiver():
    """Un datagrama malformado no tumba el hilo."""
    creds = _creds()
    srv = AudioServer(EchoManager(), port=0, stream_id=creds.stream_id,
                      session_key=creds.session_key)
    srv.start()
    port = srv.bound_port
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.sendto(_raw_v3(3, b'\x01\x02\x03'), ('127.0.0.1', port))
    time.sleep(0.3)
    assert any(t.name == 'audio-recv' and t.is_alive() for t in srv._threads)
    cli = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                       role='client', stream_id=creds.stream_id,
                       session_key=creds.session_key)
    cli._seq = 1
    for _ in range(20):
        cli.send_frame(_frame())
        time.sleep(0.01)
    t0 = time.monotonic()
    while srv.stats['frames_in'] < 20 and time.monotonic() - t0 < 5:
        time.sleep(0.05)
    assert srv.stats['frames_in'] == 20
    assert any(t.name == 'audio-recv' and t.is_alive() for t in srv._threads)
    srv.stop()
    cli.close()
    s.close()


def test_random_datagrams_do_not_kill_threads():
    """1 000 datagramas aleatorios (semilla fija) sin tumbar ningún hilo."""
    creds = _creds()
    srv = AudioServer(EchoManager(), port=0, stream_id=creds.stream_id,
                      session_key=creds.session_key)
    srv.start()
    port = srv.bound_port
    rng = np.random.default_rng(12345)
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    for _ in range(1000):
        size = int(rng.integers(0, 96))
        data = rng.integers(0, 256, size=size).astype(np.uint8).tobytes()
        s.sendto(data, ('127.0.0.1', port))
    time.sleep(0.3)
    assert all(t.is_alive() for t in srv._threads)
    cli = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                       role='client', stream_id=creds.stream_id,
                       session_key=creds.session_key)
    for _ in range(10):
        cli.send_frame(_frame())
        time.sleep(0.01)
    t0 = time.monotonic()
    while srv.stats['frames_in'] < 10 and time.monotonic() - t0 < 5:
        time.sleep(0.05)
    assert srv.stats['frames_in'] == 10
    srv.stop()
    cli.close()
    s.close()


# ------------------------------------------------------------------ 10.4 recursos
def test_out_of_window_fragment_resyncs_and_buffer_bounded():
    """Un salto grande de numeración resincroniza la ventana sin crecer el buffer.

    Antes este fragmento se rechazaba y el receptor quedaba sordo; el test
    anterior fijaba ese defecto. La garantía legítima que se conserva es la
    memoria acotada: la ventana nunca supera ``MAX_PENDING_FRAMES``. Ahora el
    fragmento autenticado por delante de la ventana provoca la recuperación.
    """
    creds = _creds()
    srv = AudioServer(EchoManager(), port=0, stream_id=creds.stream_id,
                      session_key=creds.session_key)
    srv.start()
    port = srv.bound_port
    cli = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                       role='client', stream_id=creds.stream_id,
                       session_key=creds.session_key)
    cli._seq = 1000
    cli.send_frame(_frame())
    time.sleep(0.2)
    # Recuperación: la trama 1000 se entrega (no queda sorda).
    assert srv.stats['frames_in'] == 1
    assert srv.channel.stats_frag['frags_out_of_window'] >= 1
    assert srv.channel.stats['lost'] >= 1000
    assert len(srv.channel._frame_buf) <= MAX_PENDING_FRAMES
    srv.stop()
    cli.close()


def test_duplicate_fragment_counted():
    ch = AudioChannel(local_port=0)
    p = _frag_dict(0, 0, 2)
    assert ch._accept_fragment(p) == 'accepted'
    assert ch._accept_fragment(p) == 'duplicate'
    assert ch.stats_frag['frags_duplicate'] == 1
    ch.close()


def test_inconsistent_frag_total_rejected():
    ch = AudioChannel(local_port=0)
    assert ch._accept_fragment(_frag_dict(0, 0, 2)) == 'accepted'
    assert ch._accept_fragment(_frag_dict(0, 1, 3)) == 'inconsistent'
    assert ch.stats_frag['frags_inconsistent'] == 1
    ch.close()


def test_oversize_frame_rejected():
    ch = AudioChannel(local_port=0, max_frame_bytes=100)
    p = _frag_dict(0, 0, 1, payload=b'\x00' * 120)
    assert ch._accept_fragment(p) == 'oversize'
    assert 0 not in ch._frame_buf
    assert ch.stats_frag['frames_oversize'] == 1
    ch.close()


def test_incomplete_frame_expires():
    ch = AudioChannel(local_port=0, frame_ttl=0.05)
    ch._accept_fragment(_frag_dict(0, 0, 2))
    assert 0 in ch._frame_buf
    time.sleep(0.1)
    ch._expire_frames()
    assert 0 not in ch._frame_buf
    assert ch.stats_frag['frames_expired'] == 1
    ch.close()


def test_close_releases_socket_and_clears_buffers():
    ch = AudioChannel(local_port=0)
    ch._accept_fragment(_frag_dict(0, 0, 2))
    assert ch._frame_buf
    ch.close()
    with pytest.raises(OSError):
        ch._sock.recvfrom(1)
    assert ch._frame_buf == {}


def test_repeated_start_stop_no_residual_threads():
    creds = _creds()
    srv = AudioServer(EchoManager(), port=0, stream_id=creds.stream_id,
                      session_key=creds.session_key)
    for _ in range(3):
        srv.start()
        assert all(t.is_alive() for t in srv._threads)
        srv.stop()
        assert not any(t.is_alive() for t in srv._threads)


# ------------------------------------------------------------- 10.5 integración
def test_audioserver_loopback_echo_content():
    """Integración: AudioServer real + motor simulado en loopback conserva el audio."""
    creds = _creds()
    srv = AudioServer(EchoManager(), port=0, stream_id=creds.stream_id,
                      session_key=creds.session_key)
    srv.start()
    port = srv.bound_port
    cli = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                       role='client', stream_id=creds.stream_id,
                       session_key=creds.session_key)
    received = []
    for i in range(5):
        x = _frame()
        cli.send_frame(x)
        out = cli.recv_frame_frag(timeout=2.0)
        assert out is not None
        received.append(out)
    assert srv.stats['frames_in'] >= 5
    for out in received:
        assert np.abs(out - _frame()).max() <= 1 / 32768 + 1e-6
    srv.stop()
    cli.close()


def test_thread_state_reported_in_status():
    creds = _creds()
    srv = AudioServer(EchoManager(), port=0, stream_id=creds.stream_id,
                      session_key=creds.session_key)
    srv.start()
    st = srv.status()
    assert 'threads' in st
    assert st['threads'].get('audio-recv') is True
    assert st['transport_bound'] is True
    assert st['stream_id'] == creds.stream_id
    srv.stop()
