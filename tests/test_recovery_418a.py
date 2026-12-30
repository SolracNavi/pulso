"""Pruebas de recuperación del transporte ante discontinuidades de numeración.

Reproduce la metodología de ``exp_corte_historico.py`` de una revisión interna:
un salto en la numeración del cliente (pérdida simulada de N tramas) no debe
dejar sordo al receptor. Se cubren dos clases de evidencia, separadas:

- **Numeración simulada**: se adelanta ``_seq`` del cliente (discontinuidad
  determinista, sin depender del reloj). Debe recibirse el 100 % de las tramas
  legítimas posteriores.
- **Interrupción temporal efectiva**: un relé UDP descarta el tráfico durante
  una ventana real de tiempo (subida/bajada/bidireccional), en loopback.

Todo usa audio sintético, credenciales sintéticas, puertos efímeros y motor
simulado (eco); sin GPU, audio real ni red externa.
"""
from __future__ import annotations

import select
import socket
import threading
import time

import numpy as np
import pytest

from audio.constants import FRAME_SAMPLES
from server.audio_server import AudioServer
from transport.channel import AudioChannel
from transport.credentials import generate_transport_credentials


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


def _marked_frame(i: int) -> np.ndarray:
    f = _frame()
    f[0, 0] = (i % 10000) / 32767.0
    f[0, 1] = (i // 10000) / 32767.0
    return f


def _marker(out: np.ndarray) -> int:
    return int(round(out[0, 1] * 32768)) * 10000 + int(round(out[0, 0] * 32768))


def _creds():
    return generate_transport_credentials()


def _channel_pair(creds):
    srv = AudioChannel(local_port=0, local_host='127.0.0.1', role='server',
                       stream_id=creds.stream_id, session_key=creds.session_key)
    cli = AudioChannel(local_port=0, remote_host='127.0.0.1',
                       remote_port=srv.bound_port, local_host='127.0.0.1',
                       role='client', stream_id=creds.stream_id,
                       session_key=creds.session_key)
    return srv, cli


# ------------------------------------------------------------------- numeración
@pytest.mark.parametrize('gap', [1, 8, 16, 31, 32, 33, 50, 75, 200, 250])
def test_numbering_gap_recovers_75_of_75(gap: int):
    """Tras perder `gap` tramas consecutivas, se reciben las 75 legítimas posteriores.

    Reproduce ``exp_corte_historico.py``: 80 tramas, salto de numeración en la
    trama 5, y conteo de las 75 tramas posteriores. Sin reconexión manual.
    """
    creds = _creds()
    srv, cli = _channel_pair(creds)
    f = _frame()
    got = 0
    for i in range(80):
        if i == 5:
            cli._seq += gap  # discontinuidad de numeración
        cli.send_frame(f)
        out = srv.recv_frame_frag(timeout=1.0, plc='silence')
        if out is not None and i >= 5:
            got += 1
    assert got == 75, f'gap={gap}: esperadas 75/75 tramas posteriores, recibidas {got}'
    # La pérdida se contabiliza (sin reconstruir tramas).
    assert srv.stats['lost'] >= gap
    # La memoria del reensamblado permanece acotada.
    assert len(srv._frame_buf) <= srv._max_pending_frames
    srv.close()
    cli.close()


def test_gap_within_window_does_not_resync():
    """Una pérdida menor que la ventana (16 < 32) se absorbe sin resincronizar.

    Distingue la ventana de 32 tramas de una ventana menor: el salto de 16 se
    salta por la vía normal (``lost``), sin disparar ``frags_out_of_window``.
    """
    creds = _creds()
    srv, cli = _channel_pair(creds)
    f = _frame()
    for i in range(80):
        if i == 5:
            cli._seq += 16
        cli.send_frame(f)
        srv.recv_frame_frag(timeout=1.0, plc='silence')
    assert srv.stats_frag['frags_out_of_window'] == 0
    assert srv.stats['lost'] >= 16
    srv.close()
    cli.close()


# ------------------------------------------------------------ interrupción real
class _Relay:
    """Relé UDP loopback con interrupción selectiva de subida/bajada."""

    def __init__(self, dst_port: int):
        self.dst = ('127.0.0.1', dst_port)
        self.a = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.a.bind(('127.0.0.1', 0))  # lado cliente
        self.b = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.b.bind(('127.0.0.1', 0))  # lado servidor
        self.up = self.down = True
        self.run = True
        self.client_addr = None
        self.t = threading.Thread(target=self._loop, daemon=True)
        self.t.start()

    def _loop(self):
        while self.run:
            for k in select.select([self.a, self.b], [], [], 0.05)[0]:
                try:
                    m, ad = k.recvfrom(65535)
                except OSError:
                    continue
                if k is self.a:
                    self.client_addr = ad
                    if self.up:
                        self.b.sendto(m, self.dst)
                elif self.down and self.client_addr is not None:
                    self.a.sendto(m, self.client_addr)

    @property
    def client_port(self) -> int:
        return self.a.getsockname()[1]

    def close(self):
        self.run = False
        self.t.join(timeout=2)
        self.a.close()
        self.b.close()


def _run_interruption(duration: float, direction: str) -> int:
    """Corta el transporte durante `duration` s en `direction` y cuenta ecos posteriores."""
    creds = _creds()
    srv = AudioServer(EchoManager(), port=0, stream_id=creds.stream_id,
                      session_key=creds.session_key)
    srv.start()
    relay = _Relay(srv.bound_port)
    cli = AudioChannel(local_port=0, remote_host='127.0.0.1',
                       remote_port=relay.client_port, local_host='127.0.0.1',
                       role='client', stream_id=creds.stream_id,
                       session_key=creds.session_key)
    echoes: list[tuple[float, int]] = []
    stop = threading.Event()

    def recv():
        while not stop.is_set():
            out = cli.recv_frame_frag(timeout=0.05, plc='silence')
            if out is not None:
                echoes.append((time.monotonic(), _marker(out)))

    rt = threading.Thread(target=recv, daemon=True)
    rt.start()
    t0 = time.monotonic()
    cut_start = t0 + 1.0
    cut_end = cut_start + duration
    i = 0
    while time.monotonic() < cut_end + 3.0:
        now = time.monotonic()
        active = not (cut_start <= now < cut_end)
        if direction in ('up', 'both'):
            relay.up = active
        if direction in ('down', 'both'):
            relay.down = active
        cli.send_frame(_marked_frame(i))
        i += 1
        time.sleep(max(0.0, t0 + i * 0.04 - time.monotonic()))
    time.sleep(0.3)
    stop.set()
    rt.join(timeout=2)
    post = [m for (ts, m) in echoes if ts > cut_end]
    srv.stop()
    cli.close()
    relay.close()
    return len(post)


@pytest.mark.parametrize('duration', [1.4, 2.0, 8.0])
def test_bidirectional_interruption_recovers(duration: float):
    """Un corte bidireccional real de `duration` s no deja sordo al receptor.

    Sin reconexión manual: tras el corte se siguen recibiendo ecos (recuperación
    automática). Esperado ~75 tramas en los 3 s posteriores; se exige una
    mayoría clara para descartar sordera permanente.
    """
    got = _run_interruption(duration, 'both')
    assert got >= 40, f'corte bidireccional {duration}s: solo {got} ecos posteriores'


@pytest.mark.parametrize('direction', ['up', 'down'])
def test_oneway_interruption_recovers(direction: str):
    """Corte de subida y de bajada por separado: recuperación automática."""
    got = _run_interruption(2.0, direction)
    assert got >= 40, f'corte de {direction} 2s: solo {got} ecos posteriores'
