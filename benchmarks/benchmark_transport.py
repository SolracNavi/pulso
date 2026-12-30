#!/usr/bin/env python3
"""Benchmark comparativo del transporte UDP.

Mide SOLO el transporte (sin inferencia real): servidor `AudioServer` con un
gestor simulado determinista (eco con retardo `--proc-ms`, por defecto 0 para
aislar el coste de transporte). Cliente en loopback (127.0.0.1, puerto efímero)
que envía tramas a ritmo fijo de 40 ms y recibe el eco en un hilo independiente.

Todo es sintético y local: no usa GPU, audio real, credenciales ni red externa.

Salida: JSON estructurado con medianas/percentiles/jitter/CPU/memoria/descartes,
más un desglose de los relojes por etapa que ya registra `AudioServer`.

Uso:
    .venv/bin/python benchmarks/benchmark_transport.py --seconds 60 --repeats 3 --out /tmp/bench_before.json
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
from transport import packet
from transport.channel import AudioChannel
from transport.credentials import generate_transport_credentials


class EchoManager:
    """Inferencia simulada determinista: eco con un retardo fijo (sin JAX/GPU)."""

    def __init__(self, proc_ms: float):
        self.proc_ms = proc_ms

    def process_chunk(self, frame: np.ndarray) -> np.ndarray:
        if self.proc_ms > 0:
            time.sleep(self.proc_ms / 1000.0)
        # Estéreo para que la respuesta tenga el mismo formato que el motor.
        if frame.ndim == 1:
            frame = np.stack([frame, frame], axis=-1)
        return np.ascontiguousarray(frame, dtype=np.float32)


def _frame(i: int) -> np.ndarray:
    """Señal sintética determinista (seno 220 Hz), mono."""
    t = (np.arange(FRAME_SAMPLES) + i * FRAME_SAMPLES) / SAMPLE_RATE
    return (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32).reshape(-1, 1)


def _rss_kb() -> int:
    try:
        with open('/proc/self/status') as f:
            for line in f:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def _pct(samples: list[float], p: float) -> float:
    if not samples:
        return 0.0
    s = sorted(samples)
    n = len(s)
    return s[min(n - 1, int(n * p))]


def _summary(samples: list[float]) -> dict:
    if not samples:
        return {'n': 0, 'mean_ms': 0.0, 'p50_ms': 0.0, 'p95_ms': 0.0,
                'p99_ms': 0.0, 'max_ms': 0.0}
    ms = [x * 1000.0 for x in samples]
    return {
        'n': len(ms),
        'mean_ms': round(float(np.mean(ms)), 3),
        'p50_ms': round(_pct(ms, 0.50), 3),
        'p95_ms': round(_pct(ms, 0.95), 3),
        'p99_ms': round(_pct(ms, 0.99), 3),
        'max_ms': round(max(ms), 3),
    }


def micro_benchmark(iterations: int = 20000) -> dict:
    """Coste puro de codificación/autenticación/validación/reensamblado (sin sockets).

    Mide pack_fragment_v3 + unpack_fragment_v3 + int16->float32 de una trama
    estéreo completa (7 fragmentos). Incluye el coste HMAC-SHA256 de autenticación
    por datagrama.
    """
    from transport import packet
    from transport.credentials import generate_transport_credentials
    creds = generate_transport_credentials()
    samples = np.stack([_frame(0)[:, 0], _frame(0)[:, 0]], axis=1)
    payload = packet.float32_to_int16_bytes(samples)
    max_payload = packet.MAX_PAYLOAD_V3
    n = (len(payload) + max_payload - 1) // max_payload
    frags = [packet.pack_fragment_v3(
        payload[i * max_payload:(i + 1) * max_payload],
        stream_id=creds.stream_id, direction=packet.DIR_CLIENT_TO_SERVER,
        frame_id=0, frag_index=i, frag_total=n, timestamp=0,
        direction_key=creds.client_key) for i in range(n)]
    t0 = time.perf_counter()
    for _ in range(iterations):
        parts = []
        for d in frags:
            p = packet.unpack_fragment_v3(d, creds.client_key)
            if p is not None:
                parts.append(p['payload'])
        joined = b''.join(parts)
        packet.int16_bytes_to_float32(joined, samples.shape[0], samples.shape[1])
    dt = time.perf_counter() - t0
    per_frame_us = (dt / iterations) * 1e6
    return {'iterations': iterations, 'fragments_per_frame': n,
            'ns_per_frame': round(per_frame_us * 1000.0, 1),
            'us_per_frame': round(per_frame_us, 3)}


def run_once(seconds: float, proc_ms: float) -> dict:
    n_frames = int(seconds * FRAMES_PER_SEC)
    creds = generate_transport_credentials()
    srv = AudioServer(EchoManager(proc_ms), port=0, stream_id=creds.stream_id,
                      session_key=creds.session_key)
    srv.start()
    port = srv.bound_port
    cli = AudioChannel(local_port=0, remote_host='127.0.0.1', remote_port=port,
                       role='client', stream_id=creds.stream_id,
                       session_key=creds.session_key)
    interval = 1.0 / FRAMES_PER_SEC

    send_ts: list[float] = []
    recv_ts: list[float] = []
    errors: list[str] = []

    t0 = time.monotonic()

    def send_loop():
        try:
            for i in range(n_frames):
                send_ts.append(time.monotonic())
                cli.send_frame(_frame(i))
                target = t0 + (i + 1) * interval
                dt = target - time.monotonic()
                if dt > 0:
                    time.sleep(dt)
        except OSError:
            pass

    def recv_loop():
        deadline = time.monotonic() + seconds + 30
        got = 0
        while got < n_frames - 1 and time.monotonic() < deadline:
            try:
                out = cli.recv_frame_frag(timeout=0.1)
            except Exception as e:  # noqa: BLE001 — instrumentación, se reporta
                errors.append(repr(e))
                break
            if out is not None:
                recv_ts.append(time.monotonic())
                got += 1

    cpu0 = os.times()
    rss0 = _rss_kb()
    sender = threading.Thread(target=send_loop, daemon=True)
    receiver = threading.Thread(target=recv_loop, daemon=True)
    sender.start()
    receiver.start()
    sender.join()
    receiver.join()
    wall = time.monotonic() - t0
    cpu1 = os.times()
    rss1 = _rss_kb()
    st = srv.status()
    srv.stop()
    cli.close()

    # RTT por loopback: eco de la trama i llega en recv_ts[i] (ordenado, sin pérdidas).
    rtts = [recv_ts[i] - send_ts[i] for i in range(min(len(send_ts), len(recv_ts)))]
    # Jitter: desviación de los intervalos entre ecos recibidos.
    intervals = [recv_ts[i + 1] - recv_ts[i] for i in range(len(recv_ts) - 1)]

    cpu_user = cpu1.user - cpu0.user
    cpu_sys = cpu1.system - cpu0.system
    return {
        'wall_s': round(wall, 3),
        'frames_sent': len(send_ts),
        'frames_echoed': len(recv_ts),
        'rtt': _summary(rtts),
        'echo_interval': _summary(intervals),
        'echo_interval_jitter_ms': round(float(np.std(intervals)) * 1000.0, 3) if intervals else 0.0,
        'cpu_user_s': round(cpu_user, 3),
        'cpu_sys_s': round(cpu_sys, 3),
        'cpu_core_frac': round((cpu_user + cpu_sys) / wall, 3) if wall else 0.0,
        'rss_start_kb': rss0,
        'rss_end_kb': rss1,
        'server': {
            'frames_in': st['frames_in'],
            'frames_out': st['frames_out'],
            'dropped_input': st['dropped_input'],
            'dropped_output': st['dropped_output'],
            'transport': st['transport'],
            'frag': st['frag'],
            'timings': st['timings'],
        },
        'errors': errors[:5],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=60.0)
    ap.add_argument('--proc-ms', type=float, default=0.0,
                    help='Retardo simulado de inferencia por trama (0 = transporte puro).')
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--out', required=True, help='Ruta del JSON de salida.')
    args = ap.parse_args()

    runs = [run_once(args.seconds, args.proc_ms) for _ in range(args.repeats)]
    result = {
        'metadata': {
            'tool': 'benchmark_transport.py',
            'seconds': args.seconds,
            'proc_ms': args.proc_ms,
            'repeats': args.repeats,
            'frame_ms': 40,
            'frame_samples': FRAME_SAMPLES,
            'sample_rate': SAMPLE_RATE,
            'signal': 'sine 220 Hz sintética, mono',
            'engine': 'EchoManager simulado (sin JAX/GPU)',
            'transport': '127.0.0.1 loopback, puerto efímero, v3 int16 autenticado (HMAC-SHA256)',
            'protocol': 'v3',
            'header_bytes': packet.HEADER_V3,
            'auth_tag_bytes': packet.AUTH_TAG_BYTES,
            'max_datagram_bytes': packet.MAX_DATAGRAM_BYTES,
            'max_payload_bytes': packet.MAX_PAYLOAD_V3,
        },
        'micro': micro_benchmark(),
        'runs': runs,
    }
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
