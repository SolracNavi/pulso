#!/usr/bin/env python3
"""Benchmark del pipeline COMPLETO (encoder + LLM + decoder) por trama.

Corrige la metodología anterior: mide `StreamSession.process` (que incluye el
encoder SpectroStream, el Depthformer y el decodificador a audio) trama a trama,
con entrada de audio real y sincronización asíncrona correcta.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import argparse
import json
import time
from pathlib import Path

import numpy as np
import jax
import psutil

from inference.engine import MRT3Engine, FRAME_SAMPLES, SAMPLE_RATE
from inference.streaming import StreamSession


def gpu_vram() -> dict:
    import subprocess
    try:
        out = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5)
        used, total, util = out.stdout.strip().split(', ')
        return {'vram_used_gb': round(int(used) / 1024, 2),
                'vram_total_gb': round(int(total) / 1024, 2),
                'gpu_util': float(util)}
    except Exception:
        return {}


def synth_input(seconds: float) -> np.ndarray:
    """Genera una progresión de acordes (Am-F-C-G) como entrada musical."""
    sr = SAMPLE_RATE
    t = np.arange(int(sr * seconds)) / sr

    def note(f, tt):
        return 0.3 * np.sin(2 * np.pi * f * tt) + 0.15 * np.sin(2 * np.pi * 2 * f * tt)

    chords = [(220.0, 261.63, 329.63), (174.61, 220.0, 261.63),
              (130.81, 164.81, 196.0), (98.0, 123.47, 146.83)]
    seg = int(sr)
    L = np.zeros(int(sr * seconds), dtype=np.float32)
    R = np.zeros(int(sr * seconds), dtype=np.float32)
    for i in range(min(len(chords), int(seconds))):
        a, b, c = chords[i]
        ts = t[i * seg:(i + 1) * seg]
        for k in range(8):
            s = int(k * seg / 8)
            e = s + int(seg / 8 * 0.6)
            L[i * seg + s:i * seg + e] += note(a, ts[:e - s]) * 0.5
            R[i * seg + s:i * seg + e] += note(c, ts[:e - s]) * 0.5
        L[i * seg:(i + 1) * seg] += note(a / 2, ts) * 0.3
    stereo = np.stack([L, R], axis=-1)
    return (stereo / (np.abs(stereo).max() + 1e-9) * 0.7).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--duration', type=float, default=60.0)
    ap.add_argument('--output', default='benchmarks/benchmark_full_60s.json')
    ap.add_argument('--prompt', default='bass')
    ap.add_argument('--role', default='bass')
    args = ap.parse_args()

    gpu = jax.devices('gpu')[0]
    jax.config.update('jax_default_device', gpu)
    print('GPU:', gpu, flush=True)

    t0 = time.time()
    engine = MRT3Engine(checkpoint_path='models/magenta-rt-v3/checkpoints/mrt3_base.safetensors')
    load_sec = time.time() - t0
    print(f'Carga: {load_sec:.1f}s', flush=True)

    session = engine.new_session(style=args.prompt, role=args.role)
    audio = synth_input(args.duration)
    num_frames = audio.shape[0] // FRAME_SAMPLES

    latencies = []
    t_start = time.time()
    for i in range(num_frames):
        frame = audio[i * FRAME_SAMPLES:(i + 1) * FRAME_SAMPLES]
        t0 = time.time()
        out = session.process(frame)  # encoder + LLM + decoder, con device_get interno
        # session.process ya sincroniza (device_get) la salida de audio
        latencies.append((time.time() - t0) * 1000)
    total = time.time() - t_start

    lat = np.array(latencies)
    rtf = total / args.duration
    metrics = {
        'pipeline': 'encoder+llm+decoder',
        'input': 'progresión de acordes (síntesis)',
        'duration_s': args.duration,
        'frames': num_frames,
        'load_sec': round(load_sec, 1),
        'total_sec': round(total, 2),
        'rtf': round(rtf, 4),
        'ms_frame_mean': round(float(lat.mean()), 2),
        'ms_frame_p50': round(float(np.percentile(lat, 50)), 2),
        'ms_frame_p95': round(float(np.percentile(lat, 95)), 2),
        'ms_frame_p99': round(float(np.percentile(lat, 99)), 2),
        'ms_frame_max': round(float(lat.max()), 2),
        'ram_gb': round(psutil.Process().memory_info().rss / 1e9, 2),
        **gpu_vram(),
        'prompt': args.prompt, 'role': args.role,
    }
    print(json.dumps(metrics, indent=2))
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(metrics, indent=2))
    print(f'-> {args.output}')


if __name__ == '__main__':
    main()
