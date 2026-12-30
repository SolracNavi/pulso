"""Tests del simulador de pérdidas y PLC."""
from __future__ import annotations

import numpy as np
import pytest

from transport import packet
from transport.channel import AudioChannel
from transport.loss_sim import LossSimulator
from transport.credentials import generate_transport_credentials
from audio.constants import FRAME_SAMPLES


def _frame(freq=220.0):
    t = np.arange(FRAME_SAMPLES) / 48000
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32).reshape(-1, 1)


def _frags(samples, creds, frame_id, max_datagram=packet.MAX_DATAGRAM_BYTES):
    payload = packet.float32_to_int16_bytes(samples)
    max_payload = (max_datagram - packet.HEADER_V3) & ~1
    n = (len(payload) + max_payload - 1) // max_payload
    return [packet.pack_fragment_v3(
        payload[i * max_payload:(i + 1) * max_payload],
        stream_id=creds.stream_id, direction=packet.DIR_CLIENT_TO_SERVER,
        frame_id=frame_id, frag_index=i, frag_total=n, timestamp=0,
        direction_key=creds.client_key) for i in range(n)]


def test_int16_roundtrip_quantization():
    x = _frame()
    payload = packet.float32_to_int16_bytes(x)
    y = packet.int16_bytes_to_float32(payload, x.shape[0], x.shape[1])
    assert y.shape == x.shape
    assert np.abs(x - y).max() <= 1 / 32768 + 1e-6


def test_int16_halves_size():
    x = _frame()
    f32 = packet.audio_to_payload(x)
    i16 = packet.float32_to_int16_bytes(x)
    assert len(i16) == len(f32) // 2


def test_fragment_roundtrip():
    creds = generate_transport_credentials()
    x = _frame()
    frags = _frags(x, creds, 0)
    parts = []
    for d in frags:
        p = packet.unpack_fragment_v3(d, creds.client_key)
        assert p is not None and p['frame_id'] == 0
        parts.append(p['payload'])
    payload = b''.join(parts)
    y = packet.int16_bytes_to_float32(payload, x.shape[0], x.shape[1])
    assert np.abs(x - y).max() <= 1 / 32768 + 1e-6


def test_plc_reuse_recovers_missing_fragment():
    creds = generate_transport_credentials()
    ch = AudioChannel(local_port=0)
    x0 = _frame(220.0)
    frags0 = _frags(x0, creds, 0)
    # frame 0 completo -> se almacena como referencia
    entry0 = {'total': len(frags0),
              'received': {i: packet.unpack_fragment_v3(d, creds.client_key)['payload']
                           for i, d in enumerate(frags0)}}
    p0 = ch._reassemble(0, entry0, 'reuse')
    assert p0 is not None and ch._last_frame_frags is not None
    # frame 1 con un fragmento faltante
    x1 = _frame(220.0)
    frags1 = _frags(x1, creds, 1)
    missing = len(frags1) // 2
    entry1 = {'total': len(frags1),
              'received': {i: packet.unpack_fragment_v3(d, creds.client_key)['payload']
                           for i, d in enumerate(frags1) if i != missing}}
    p1 = ch._reassemble(1, entry1, 'reuse')
    assert p1 is not None
    # La longitud del frame recuperado debe coincidir con la original.
    assert len(p1) == len(b''.join(
        packet.unpack_fragment_v3(d, creds.client_key)['payload'] for d in frags1))
    assert ch.stats_frag['frags_lost'] == 1
    assert ch.stats_frag['frames_partial'] == 1
    assert ch.stats_frag['frames_recovered'] == 1


def test_loss_simulator_deterministic():
    datagrams = [bytes([i]) * 100 for i in range(100)]
    s1 = LossSimulator(loss_rate=0.1, seed=42)
    s2 = LossSimulator(loss_rate=0.1, seed=42)
    assert s1.process(datagrams) == s2.process(datagrams)
    # con loss 0 no se pierde nada
    s0 = LossSimulator(loss_rate=0.0, seed=0)
    assert len(s0.process(datagrams)) == 100
