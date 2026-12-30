"""Pruebas del formato de paquete del transporte UDP."""
import numpy as np

from transport import packet


def test_pack_unpack_roundtrip():
    payload = b'hello world audio'
    pkt = packet.pack_packet(payload, seq=42, timestamp=12345, type_=packet.TYPE_AUDIO)
    u = packet.unpack_packet(pkt)
    assert u is not None
    assert u['type'] == packet.TYPE_AUDIO
    assert u['seq'] == 42
    assert u['timestamp'] == 12345
    assert u['payload'] == payload


def test_audio_payload_roundtrip():
    samples = np.arange(24, dtype=np.float32).reshape(6, 4)
    raw = packet.audio_to_payload(samples)
    back = np.frombuffer(raw, dtype=np.float32).reshape(6, 4)
    assert np.array_equal(samples, back)


def test_reject_bad_magic():
    pkt = packet.pack_packet(b'x', seq=0, timestamp=0)
    bad = bytearray(pkt)
    bad[0] = 0xFF  # romper magic
    assert packet.unpack_packet(bytes(bad)) is None
