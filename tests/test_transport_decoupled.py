"""Tests de regresión del transporte desacoplado.

Verifica que el AudioServer desacoplado mantiene ~25 tramas/s con procesamiento
de 38 ms (sin descartes) y descarta la trama más antigua ante sobrecarga.
"""
from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from server.audio_server import AudioServer
from transport.channel import AudioChannel
from transport.credentials import generate_transport_credentials
from audio.constants import FRAME_SAMPLES


class MockManager:
    def __init__(self, proc_ms: float):
        self.proc_ms = proc_ms

    def process_chunk(self, frame):
        time.sleep(self.proc_ms / 1000)
        return np.zeros((FRAME_SAMPLES, 2), np.float32)


def _frame():
    t = np.arange(FRAME_SAMPLES) / 48000
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32).reshape(-1, 1)


def _run(proc_ms: float, n: int = 150, interval: float = 0.04, timeout: float = 20.0):
    # Puerto efímero (port=0): el sistema operativo asigna uno libre, sin
    # depender del puerto fijo 7861 ni interferir con servicios activos.
    creds = generate_transport_credentials()
    srv = AudioServer(MockManager(proc_ms), port=0, stream_id=creds.stream_id,
                      session_key=creds.session_key)
    srv.start()
    port = srv.bound_port
    assert port > 0, 'el SO debió asignar un puerto efímero'
    cli = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                       role='client', stream_id=creds.stream_id,
                       session_key=creds.session_key)

    def feed():
        try:
            for i in range(n):
                cli.send_frame(_frame())
                time.sleep(interval)
        except OSError:
            # El socket se cerró durante la finalización: detener la alimentación.
            pass

    t = threading.Thread(target=feed, daemon=True)
    t.start()
    try:
        t0 = time.monotonic()
        while srv.stats['frames_in'] < n and time.monotonic() - t0 < timeout:
            time.sleep(0.05)
        dt = time.monotonic() - t0
        fps = srv.stats['frames_in'] / dt if dt > 0 else 0.0
        st = dict(srv.stats)
    finally:
        # Cierre determinista de hilos y sockets incluso si la prueba falla.
        srv.stop()
        cli.close()
        t.join(timeout=2)
    return fps, st


def test_decoupled_keeps_up_at_38ms():
    fps, st = _run(38.0)
    assert st['dropped_input'] == 0, st
    assert fps >= 20, f'throughput demasiado bajo: {fps:.1f} tramas/s'


def test_decoupled_no_output_drop_at_38ms():
    _, st = _run(38.0)
    assert st['dropped_output'] == 0, st


def test_decoupled_drops_oldest_under_overload():
    """Con proceso de 80 ms (2× real-time), la cola acotada debe descartar."""
    fps, st = _run(80.0, n=100)
    # El worker no puede seguir el ritmo -> descarta las tramas más antiguas.
    assert st['dropped_input'] > 0, st
