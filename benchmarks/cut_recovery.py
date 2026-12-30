#!/usr/bin/env python3
"""Medición de recuperación tras cortes reales de transporte.

Corta el transporte UDP (subida, bajada o bidireccional) durante una ventana de
tiempo real mediante un relé loopback que descarta datagramas, y mide cuántas
tramas legítimas posteriores se reciben sin reconexión manual.

Todo es sintético y local (loopback, puerto efímero, credenciales sintéticas,
motor simulado eco). No usa GPU, audio real ni red externa.

Uso:
    .venv/bin/python benchmarks/cut_recovery.py --out /tmp/cortes.json
"""
from __future__ import annotations

import argparse
import json
import select
import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from audio.constants import FRAME_SAMPLES
from server.audio_server import AudioServer
from transport.channel import AudioChannel
from transport.credentials import generate_transport_credentials


class EchoManager:
    def process_chunk(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 1:
            frame = np.stack([frame, frame], axis=-1)
        return np.ascontiguousarray(frame, dtype=np.float32)


class _Relay:
    def __init__(self, dst_port: int):
        self.dst = ('127.0.0.1', dst_port)
        self.a = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.a.bind(('127.0.0.1', 0))
        self.b = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.b.bind(('127.0.0.1', 0))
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


def _frame(i: int) -> np.ndarray:
    t = np.arange(FRAME_SAMPLES) / 48000
    x = (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    f = np.stack([x, x], axis=1)
    f[0, 0] = (i % 10000) / 32767.0
    f[0, 1] = (i // 10000) / 32767.0
    return f


def _marker(o: np.ndarray) -> int:
    return int(round(o[0, 1] * 32768)) * 10000 + int(round(o[0, 0] * 32768))


def _cut(duration: float, direction: str) -> dict:
    creds = generate_transport_credentials()
    srv = AudioServer(EchoManager(), port=0, stream_id=creds.stream_id,
                      session_key=creds.session_key)
    srv.start()
    relay = _Relay(srv.bound_port)
    cli = AudioChannel(0, '127.0.0.1', relay.client_port, local_host='127.0.0.1',
                       role='client', stream_id=creds.stream_id,
                       session_key=creds.session_key)
    echoes = []
    stop = threading.Event()

    def recv():
        while not stop.is_set():
            o = cli.recv_frame_frag(timeout=0.05, plc='silence')
            if o is not None:
                echoes.append((time.monotonic(), _marker(o)))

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
        cli.send_frame(_frame(i))
        i += 1
        time.sleep(max(0.0, t0 + i * 0.04 - time.monotonic()))
    time.sleep(0.3)
    stop.set()
    rt.join(timeout=2)
    post = [m for (ts, m) in echoes if ts > cut_end]
    # Tiempo real de recuperación: primer eco posterior al corte.
    recovery_s = None
    post_ts = sorted(ts for (ts, _) in echoes if ts > cut_end)
    if post_ts:
        recovery_s = round(post_ts[0] - cut_end, 3)
    st = srv.status()
    srv.stop()
    cli.close()
    relay.close()
    return {
        'corte_s': duration,
        'sentido': direction,
        'tramas_posteriores_esperadas_aprox': 75,
        'tramas_posteriores_recibidas': len(post),
        'recuperacion_primer_eco_s': recovery_s,
        'servidor_fuera_de_ventana': st['frag']['frags_out_of_window'],
        'servidor_lost': st['transport']['lost'],
        'errores': st['errors'],
        'hilos_finales': [t.is_alive() for t in srv._threads],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    cases = [(d, k) for d in (1.4, 2.0, 8.0) for k in ('both',)]
    cases += [(2.0, 'up'), (2.0, 'down')]
    results = [_cut(d, k) for (d, k) in cases]
    out = {
        'metadata': {
            'tool': 'cut_recovery.py',
            'criterio': 'recuperación automática sin reconexión manual',
            'motor': 'simulado eco',
            'transport': 'loopback, puerto efímero, v3 autenticado',
        },
        'results': results,
    }
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
