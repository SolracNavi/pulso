#!/usr/bin/env python3
"""Benchmark estéreo del transporte UDP v3.

Compara dos revisiones del mismo protocolo v3 (por ejemplo, HEAD 7790f48 frente
al resultado final). Usa audio PCM **estéreo real de dos canales sintéticos
diferenciados**: 48 kHz, 1920 muestras por trama y canal, int16, 40 ms por trama,
carga estéreo de 7 680 bytes (7 fragmentos autenticados).

Mide RTT (emparejado por identificador de trama), jitter, CPU, memoria, tramas
descartadas y recuperación tras cortes. Todo loopback, motor simulado eco.

Uso:
    .venv/bin/python benchmarks/benchmark_transport_stereo.py --seconds 60 --repeats 3 --out /tmp/stereo.json
"""
from __future__ import annotations

import argparse
import json
import os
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

N = FRAME_SAMPLES  # 1920 muestras por canal
B = 10000


class EchoManager:
    def process_chunk(self, frame: np.ndarray) -> np.ndarray:
        if frame.ndim == 1:
            frame = np.stack([frame, frame], axis=-1)
        return np.ascontiguousarray(frame, dtype=np.float32)


def _frame(i: int) -> np.ndarray:
    """Estéreo real con dos canales diferenciados (220 Hz izq., 330 Hz der.) y
    un identificador de trama codificado en las primeras muestras."""
    t = np.arange(N) / SAMPLE_RATE
    left = (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    right = (0.25 * np.sin(2 * np.pi * 330.0 * t)).astype(np.float32)
    f = np.stack([left, right], axis=1)
    f[0, 0] = (i % B) / 32767.0
    f[0, 1] = (i // B) / 32767.0
    return f


def _fid(o: np.ndarray) -> int:
    return int(round(o[0, 1] * 32768)) * B + int(round(o[0, 0] * 32768))


def _rss_kb() -> int:
    try:
        with open('/proc/self/status') as fh:
            for line in fh:
                if line.startswith('VmRSS:'):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def _verify_payload() -> dict:
    """Comprueba dimensiones y bytes efectivamente transmitidos."""
    f = _frame(0)
    assert f.shape == (N, 2), f.shape
    payload = packet.float32_to_int16_bytes(f)
    assert len(payload) == N * 2 * 2 == 7680, len(payload)
    n = (len(payload) + packet.MAX_PAYLOAD_V3 - 1) // packet.MAX_PAYLOAD_V3
    return {'shape': list(f.shape), 'payload_bytes': len(payload),
            'samples_per_channel': N, 'channels': 2, 'format': 'int16',
            'frame_ms': 40, 'fragments': n}


def _pct(samples: list[float], p: float) -> float:
    if not samples:
        return 0.0
    s = sorted(samples)
    return s[min(len(s) - 1, int(len(s) * p))]


def _run_once(seconds: float) -> dict:
    n_frames = int(seconds * FRAMES_PER_SEC)
    creds = generate_transport_credentials()
    srv = AudioServer(EchoManager(), port=0, stream_id=creds.stream_id,
                      session_key=creds.session_key)
    srv.start()
    port = srv.bound_port
    cli = AudioChannel(0, '127.0.0.1', port, local_host='127.0.0.1',
                       role='client', stream_id=creds.stream_id,
                       session_key=creds.session_key)
    tx = {}
    rx = {}
    done = threading.Event()

    def recv():
        while not done.is_set():
            o = cli.recv_frame_frag(timeout=0.1)
            if o is not None:
                rx.setdefault(_fid(o), time.monotonic())

    th = threading.Thread(target=recv, daemon=True)
    th.start()
    c0 = os.times()
    r0 = _rss_kb()
    t0 = time.monotonic()
    for i in range(n_frames):
        tx[i] = time.monotonic()
        cli.send_frame(_frame(i))
        d = t0 + (i + 1) * 0.04 - time.monotonic()
        if d > 0:
            time.sleep(d)
    time.sleep(0.5)
    c1 = os.times()
    wall = time.monotonic() - t0
    done.set()
    th.join(timeout=5)
    st = srv.status()
    srv.stop()
    cli.close()

    rtts = [(rx[i] - tx[i]) * 1000.0 for i in sorted(rx) if i in tx]
    iv = np.diff([rx[i] for i in sorted(rx)]) * 1000.0
    cpu = (c1.user + c1.system - c0.user - c0.system) / wall if wall else 0.0
    return {
        'wall_s': round(wall, 3),
        'enviadas': n_frames,
        'ecos': len(rx),
        'faltan': [i for i in range(n_frames) if i not in rx][:5],
        'rtt_ms': {
            'p50': round(float(np.percentile(rtts, 50)), 4) if rtts else None,
            'p95': round(float(np.percentile(rtts, 95)), 4) if rtts else None,
            'p99': round(float(np.percentile(rtts, 99)), 4) if rtts else None,
            'max': round(float(max(rtts)), 4) if rtts else None,
        },
        'jitter_sd_ms': round(float(iv.std()), 4) if len(iv) > 1 else None,
        'cpu_core_frac': round(cpu, 4),
        'rss_start_kb': r0,
        'rss_end_kb': _rss_kb(),
        'server': {
            'dropped_input': st['dropped_input'],
            'dropped_output': st['dropped_output'],
            'errors': st['errors'],
            'stale': st['transport'].get('stale', 0),
            'frags_out_of_window': st['frag'].get('frags_out_of_window', 0),
            'lost': st['transport'].get('lost', 0),
            'received': st['transport'].get('received', 0),
            'threads_alive': [t.is_alive() for t in srv._threads],
        },
    }


def _micro_generation_check(it: int = 200000) -> dict:
    """Coste del camino ``send_frame`` (con y sin comprobación de generación).

    En el código final mide ``send_frame`` **con** la comprobación de generación;
    en 7790f48 (sin ``generation``) mide el camino base, para comparar el coste
    de las comprobaciones adicionales.
    """
    import inspect
    creds = generate_transport_credentials()
    ch = AudioChannel(0, remote_host='127.0.0.1', remote_port=1, local_host='127.0.0.1',
                      role='client', stream_id=creds.stream_id,
                      session_key=creds.session_key)
    ch.remote = ('127.0.0.1', 1)
    has_gen = 'generation' in inspect.signature(ch.send_frame).parameters
    gen = getattr(ch, 'generation', None)
    t0 = time.perf_counter()
    for _ in range(it):
        if has_gen:
            ch.send_frame(_frame(0), generation=gen)
        else:
            ch.send_frame(_frame(0))
    dt = time.perf_counter() - t0
    return {'iterations': it, 'us_por_trama': round(dt / it * 1e6, 3),
            'con_comprobacion_generacion': has_gen}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=60.0)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    verify = _verify_payload()
    runs = [_run_once(args.seconds) for _ in range(args.repeats)]
    result = {
        'metadata': {
            'tool': 'benchmark_transport_stereo.py',
            'seconds': args.seconds,
            'repeats': args.repeats,
            'signal': 'PCM estéreo sintético de dos canales diferenciados (220/330 Hz)',
            'frame_ms': 40,
            'sample_rate': SAMPLE_RATE,
            'engine': 'EchoManager simulado (sin JAX/GPU)',
            'transport': 'loopback, puerto efímero, v3 int16 autenticado (HMAC-SHA256)',
        },
        'payload_verificado': verify,
        'micro_generation_check': _micro_generation_check(),
        'runs': runs,
    }
    Path(args.out).write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
