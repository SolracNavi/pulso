#!/usr/bin/env python3
"""Prueba de reconexiones sucesivas del transporte UDP v3.

Ejercita el mecanismo de reconexión autorizada del ``AudioServer`` (el mismo que
invoca ``SessionManager.reconnect_session``): en cada ciclo se renuevan la
identidad de flujo y la clave efímera, se invalida la generación anterior, se
reinician contadores y el cliente nuevo continúa desde ``frame_id = 0``.

Todo es sintético y local (loopback, puerto efímero, motor simulado eco). No usa
GPU, audio real, credenciales reales ni red externa.

Uso:
    .venv/bin/python benchmarks/soak_reconnect.py --reconnects 20 --frames-per-cycle 50 --out .cache/benchmarks/reconnect.json
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from audio.constants import FRAME_SAMPLES, SAMPLE_RATE, FRAMES_PER_SEC
from server.audio_server import AudioServer
from transport.channel import AudioChannel
from transport.credentials import generate_transport_credentials


class EchoManager:
    """Motor simulado determinista (eco), sin JAX/GPU."""

    def process_chunk(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 1:
            frame = np.stack([frame, frame], axis=-1)
        return np.ascontiguousarray(frame, dtype=np.float32)


def _frame(i: int) -> np.ndarray:
    t = (np.arange(FRAME_SAMPLES) + i * FRAME_SAMPLES) / SAMPLE_RATE
    x = (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    return np.stack([x, x], axis=1)


def _rss_kb() -> int:
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--reconnects', type=int, default=20)
    ap.add_argument('--frames-per-cycle', type=int, default=50)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    creds = generate_transport_credentials()
    srv = AudioServer(EchoManager(), port=0, stream_id=creds.stream_id,
                      session_key=creds.session_key)
    srv.start()
    port = srv.bound_port
    interval = 1.0 / FRAMES_PER_SEC

    cycles = []
    errors: list[str] = []
    rss0 = _rss_kb()
    prev_creds = None

    for c in range(args.reconnects):
        # Cliente de la generación actual.
        cli = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                           role='client', stream_id=creds.stream_id,
                           session_key=creds.session_key)
        received = 0
        old_rejected = 0
        # Si no es el primer ciclo, verificar que la generación anterior fue
        # invalidada (sus datagramas no superan la autenticación de la actual).
        if prev_creds is not None:
            prev = AudioChannel(local_port=0, remote_host='127.0.0.1',
                                remote_port=port, role='client',
                                stream_id=prev_creds.stream_id,
                                session_key=prev_creds.session_key)
            prev.send_frame(_frame(0))
            time.sleep(0.05)
            old_rejected = srv.channel.stats['invalid'] + srv.channel.stats['unauthorized']
            prev.close()

        # Enviar K tramas y recibir el eco (primera trama ceba el camino).
        sent = 0
        for i in range(args.frames_per_cycle):
            cli.send_frame(_frame(i))
            sent += 1
            target = time.monotonic() + interval
            if i > 0:
                out = cli.recv_frame_frag(timeout=1.0, plc='silence')
                if out is not None:
                    received += 1
            time.sleep(max(0.0, target - time.monotonic()))

        cycles.append({
            'cycle': c,
            'stream_id_hex': f'{creds.stream_id:016x}',
            'frames_sent': sent,
            'echoes_received': received,
            'old_generation_rejected': old_rejected,
        })

        # Reconexión autorizada (renueva identidad + clave).
        prev_creds = creds
        creds = generate_transport_credentials()
        srv.reconnect(creds.stream_id, creds.session_key)
        cli.close()

    st = srv.status()
    rss1 = _rss_kb()
    threads_after = dict(st['threads'])
    srv.stop()
    cli_check = AudioChannel(local_port=0, remote_host='127.0.0.1',
                             remote_port=port, role='client',
                             stream_id=creds.stream_id,
                             session_key=creds.session_key)
    cli_check.close()
    rss2 = _rss_kb()

    result = {
        'metadata': {
            'tool': 'soak_reconnect.py',
            'reconnects': args.reconnects,
            'frames_per_cycle': args.frames_per_cycle,
            'frame_ms': 40,
            'signal': 'sine 220 Hz sintética, estéreo',
            'engine': 'EchoManager simulado (sin JAX/GPU)',
            'transport': '127.0.0.1 loopback, puerto efímero, v3 autenticado',
        },
        'cycles': cycles,
        'total_echoes': sum(c['echoes_received'] for c in cycles),
        'server': {
            'session_binds': st['session_binds'],
            'reconnects': st['reconnects'],
            'transport': st['transport'],
            'frag': st['frag'],
            'errors': st['errors'],
            'errors_inference': st['errors_inference'],
            'frames_in': st['frames_in'],
            'frames_out': st['frames_out'],
        },
        'rss_start_kb': rss0,
        'rss_end_kb': rss1,
        'rss_after_stop_kb': rss2,
        'threads_after_run': threads_after,
        'errors': errors[:5],
    }
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
