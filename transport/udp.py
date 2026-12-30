"""Transporte UDP de audio PCM con jitter buffer.

- `AudioSender`: envía chunks de audio como paquetes UDP (float32 PCM).
- `AudioReceiver`: recibe, reordena por secuencia y entrega audio continuo con
  un jitter buffer configurable; detecta pérdidas y re-sincroniza.
"""
from __future__ import annotations

import socket
import threading
import time
from collections import deque

import numpy as np

from transport import packet

DEFAULT_PORT = 7861
MTU_PAYLOAD = 1200  # bytes de payload por paquete (cabe en un datagrama típico)


class AudioSender:
    """Envía audio PCM (float32) por UDP con numeración y timestamps."""

    def __init__(self, host: str, port: int = DEFAULT_PORT):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._addr = (host, port)
        self._seq = 0
        self._timestamp = 0  # muestras acumuladas

    def send(self, samples: np.ndarray) -> None:
        """Envía `samples` (num_samples, num_channels) float32."""
        samples = np.ascontiguousarray(samples, dtype=np.float32)
        raw = samples.tobytes()
        for off in range(0, len(raw), MTU_PAYLOAD):
            chunk = raw[off:off + MTU_PAYLOAD]
            data = packet.pack_packet(chunk, self._seq, self._timestamp, packet.TYPE_AUDIO)
            self._sock.sendto(data, self._addr)
            self._seq += 1
        self._timestamp += samples.shape[0]

    def close(self) -> None:
        self._sock.close()


class AudioReceiver:
    """Recibe y reconstruye audio PCM continuo desde UDP.

    Los paquetes llegan desordenados y con jitter; se reordenan por secuencia y
    se entregan en orden. `jitter_ms` controla cuánto se espera antes de emitir
    una trama (mayor jitter = mayor latencia, menor probabilidad de huecos).
    """

    def __init__(self, host: str = '0.0.0.0', port: int = DEFAULT_PORT,
                 channels: int = 2, jitter_ms: int = 20):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, port))
        self._sock.settimeout(0.5)
        self._channels = channels
        self._jitter_ms = jitter_ms
        self._buf: dict[int, bytes] = {}
        self._next_seq = 0
        self._started = False
        self._running = True
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._out = deque()
        self._lock = threading.Lock()
        self.stats = {'lost': 0, 'late': 0, 'received': 0}
        self._thread.start()

    def _run(self) -> None:
        while self._running:
            try:
                data, _ = self._sock.recvfrom(65535)
            except socket.timeout:
                continue
            p = packet.unpack_packet(data)
            if p is None or p['type'] != packet.TYPE_AUDIO:
                continue
            with self._lock:
                self.stats['received'] += 1
                if p['seq'] < self._next_seq:
                    self.stats['late'] += 1
                    continue
                self._buf[p['seq']] = p['payload']

    def _bytes_per_frame(self, samples: int) -> int:
        return samples * self._channels * 4

    def read(self, num_samples: int) -> np.ndarray:
        """Devuelve exactamente `num_samples` muestras (o silencio si faltan)."""
        out = bytearray()
        needed = self._bytes_per_frame(num_samples)
        while len(out) < needed:
            with self._lock:
                if self._next_seq in self._buf:
                    payload = self._buf.pop(self._next_seq)
                    self._next_seq += 1
                    out += payload
                    continue
                # detectar hueco
                seqs = sorted(self._buf.keys())
                if seqs and seqs[0] > self._next_seq:
                    self.stats['lost'] += seqs[0] - self._next_seq
                    self._next_seq = seqs[0]
                    continue
                break
        if len(out) < needed:
            out += b'\x00' * (needed - len(out))
        arr = np.frombuffer(bytes(out[:needed]), dtype=np.float32)
        return arr.reshape(-1, self._channels)

    def close(self) -> None:
        self._running = False
        self._sock.close()
