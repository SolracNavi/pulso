#!/usr/bin/env python3
"""Prueba sostenida de transporte UDP.

Sesión de al menos 10 minutos con audio sintético, motor simulado (eco
determinista) y `AudioServer` real en loopback (127.0.0.1, puerto efímero).
El cliente envía a ritmo fijo de 40 ms (reloj monotónico) y recibe el eco en
un hilo independiente. No es un bucle acelerado: respeta el reloj de audio real.

Registra: tramas enviadas/recibidas, descartes legítimos, errores, ocupación
máxima de buffers, memoria inicial/final, estado de hilos, duración efectiva y
recursos liberados al finalizar.

Uso:
    .venv/bin/python benchmarks/soak_transport.py --seconds 600 --out .cache/benchmarks/soak.json
"""
from __future__ import annotations

import argparse
import json
import os
import resource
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
    ap.add_argument('--seconds', type=float, default=600.0)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    n_frames = int(args.seconds * FRAMES_PER_SEC)
    creds = generate_transport_credentials()
    srv = AudioServer(EchoManager(), port=0, stream_id=creds.stream_id,
                      session_key=creds.session_key)
    srv.start()
    port = srv.bound_port
    cli = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                       role='client', stream_id=creds.stream_id,
                       session_key=creds.session_key)
    interval = 1.0 / FRAMES_PER_SEC

    sent = 0
    received = 0
    errors: list[str] = []
    send_ts: list[float] = []
    recv_ts: list[float] = []

    t0 = time.monotonic()
    rss0 = _rss_kb()

    def send_loop():
        nonlocal sent
        try:
            for i in range(n_frames):
                send_ts.append(time.monotonic())
                cli.send_frame(_frame(i))
                sent += 1
                target = t0 + (i + 1) * interval
                dt = target - time.monotonic()
                if dt > 0:
                    time.sleep(dt)
        except OSError as e:
            errors.append(repr(e))

    def recv_loop():
        nonlocal received
        deadline = time.monotonic() + args.seconds + 60
        while received < n_frames - 1 and time.monotonic() < deadline:
            try:
                out = cli.recv_frame_frag(timeout=0.2)
            except Exception as e:  # noqa: BLE001 — instrumentación
                errors.append(repr(e))
                break
            if out is not None:
                recv_ts.append(time.monotonic())
                received += 1

    sender = threading.Thread(target=send_loop, daemon=True)
    receiver = threading.Thread(target=recv_loop, daemon=True)
    sender.start()
    receiver.start()
    sender.join()
    receiver.join()
    wall = time.monotonic() - t0
    rss1 = _rss_kb()

    st = srv.status()
    threads_after = dict(st['threads'])
    srv.stop()
    cli.close()
    threads_stopped = {t.name: not t.is_alive() for t in srv._threads}
    rss2 = _rss_kb()
    ru = resource.getrusage(resource.RUSAGE_SELF)
    socket_closed = False
    try:
        cli._sock.recvfrom(1)
    except OSError:
        socket_closed = True

    result = {
        'metadata': {
            'tool': 'soak_transport.py',
            'seconds_target': args.seconds,
            'frame_ms': 40,
            'frame_samples': FRAME_SAMPLES,
            'sample_rate': SAMPLE_RATE,
            'signal': 'sine 220 Hz sintética, estéreo',
            'engine': 'EchoManager simulado (sin JAX/GPU)',
            'transport': '127.0.0.1 loopback, puerto efímero, v3 int16 autenticado (HMAC-SHA256)',
            'protocol': 'v3',
        },
        'duration_effective_s': round(wall, 3),
        'frames_sent': sent,
        'frames_received': received,
        'server_frames_in': st['frames_in'],
        'server_frames_out': st['frames_out'],
        'dropped_input': st['dropped_input'],
        'dropped_output': st['dropped_output'],
        'transport_stats': st['transport'],
        'frag_stats': st['frag'],
        'errors': st['errors'],
        'errors_inference': st['errors_inference'],
        'client_errors': errors[:5],
        'buf_frames_max': st['buf_frames_max'],
        'buf_frames_cur': st['buf_frames_cur'],
        'rss_start_kb': rss0,
        'rss_end_kb': rss1,
        'rss_after_stop_kb': rss2,
        'ru_maxrss_kb': ru.ru_maxrss,
        'threads_after_run': threads_after,
        'threads_stopped': threads_stopped,
        'socket_closed': socket_closed,
        'echo_interval': {},
    }
    if len(recv_ts) > 1:
        intervals = [recv_ts[i + 1] - recv_ts[i] for i in range(len(recv_ts) - 1)]
        result['echo_interval'] = {
            'mean_ms': round(float(np.mean(intervals)) * 1000, 3),
            'std_ms': round(float(np.std(intervals)) * 1000, 3),
            'max_ms': round(max(intervals) * 1000, 3),
        }

    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
